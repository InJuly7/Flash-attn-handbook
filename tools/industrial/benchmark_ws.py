"""Compare warp-specialized/persistent CUDA FA3 with real vLLM/SGLang FA3."""

import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import statistics
import torch

import benchmark as upstream
from benchmark_handwritten import error, paired_times

CASES = {
    "dense": "b9-q256-k512-h16-d128-{dtype}-full-num_splits-1",
    "ragged": "b4-q257-k384-h6-d128-{dtype}-causal-num_splits-1-varlen-True",
    "paged_tma": "b2-q4-k1024-h16-d128-{dtype}-causal-num_splits-4-page_size-128",
    "paged_gather": "b4-q1-k4096-h16-d128-{dtype}-causal-num_splits-4-page_size-1-force_split-True",
    "local": "b4-q113-k203-h6-d128-{dtype}-full-num_splits-1-window_left-64-window_right-32",
    "v_colmajor": "b9-q128-k192-h16-d128-{dtype}-full-v_colmajor-True-num_splits-1",
    "append": "b2-q4-k1024-h8-d128-{dtype}-causal-num_splits-4-page_size-128-append_kv-4",
    "softcap": "b2-q4-k1024-h16-d128-{dtype}-causal-num_splits-4-page_size-128-softcap-50.0",
}


class Params(C.Structure):
    _fields_ = (
        [
            (n, C.c_void_p)
            for n in (
                "k v o lse partial partial_lse cu_q cu_k used_k page_table metadata q_descale k_descale v_descale".split()
            )
        ]
        + [
            (n, C.c_int)
            for n in (
                "batch heads sq sk total_q total_k page_size num_pages pages_per_batch splits causal window_left window_right".split()
            )
        ]
        + [
            ("softcap", C.c_float),
            ("knew", C.c_void_p),
            ("vnew", C.c_void_p),
            ("new_len", C.c_int),
            ("pingpong", C.c_int),
            ("v_colmajor", C.c_int),
        ]
    )


def launch(fn, a, fp8, pingpong):
    p = Params(
        a.k,
        a.v,
        a.o,
        a.lse,
        a.o_partial,
        a.lse_partial,
        a.cu_q,
        a.cu_k,
        a.used_k,
        a.page_table,
        a.metadata,
        a.q_descale,
        a.k_descale,
        a.v_descale,
        a.b,
        a.h,
        a.sq,
        a.sk,
        a.total_q,
        a.total_k,
        a.page_size,
        a.num_pages,
        a.pages_per_batch,
        a.splits,
        a.causal,
        a.window_left,
        a.window_right,
        a.softcap,
        a.k_new,
        a.v_new,
        a.new_len,
        int(pingpong),
        a.v_colmajor,
    )
    stream = torch.cuda.current_stream().cuda_stream
    status = fn(a.q, C.byref(p), int(fp8), a.num_sm, int(pingpong), stream)
    if status:
        raise RuntimeError(f"WS launch error {status}")


def reference(work):
    outputs, lses = [], []
    case = work.case
    for b, (sq, sk) in enumerate(zip(work.q_lengths, work.k_lengths)):
        q = work.q_dense[b, :sq].float().transpose(0, 1)
        k = work.k_dense[b, :sk].float().transpose(0, 1)
        v = work.v_dense[b, :sk].float().transpose(0, 1)
        score = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        if case.get("softcap"):
            cap = case["softcap"]
            score = cap * torch.tanh(score / cap)
        row = torch.arange(sq, device="cuda")[:, None]
        col = torch.arange(sk, device="cuda")[None, :]
        diagonal = row + sk - sq
        allowed = torch.ones((sq, sk), device="cuda", dtype=torch.bool)
        if case["causal"]:
            allowed &= col <= diagonal
        if "window_left" in case:
            allowed &= (col >= diagonal - case["window_left"]) & (
                col <= diagonal + case["window_right"]
            )
        score.masked_fill_(~allowed, -math.inf)
        outputs.append((score.softmax(-1).nan_to_num() @ v).transpose(0, 1))
        lses.append(torch.logsumexp(score, -1))
    if case.get("varlen"):
        return torch.cat(outputs, dim=0), torch.cat(lses, dim=1)
    return torch.stack(outputs), torch.stack(lses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=list(CASES), action="append")
    parser.add_argument("--dtype", choices=("fp16", "e4m3"), action="append")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    upstream.ROOT = args.matrix_root
    cases = {
        c["id"]: c
        for c in json.loads((args.matrix_root / "shape_cases.json").read_text())[
            "cases"
        ]
    }
    routes = json.loads((args.matrix_root / "dispatch_cases.json").read_text())[
        "routes"
    ]
    lib = C.CDLL(str(args.library.resolve()), mode=C.RTLD_LOCAL)
    fn = lib.run_fa3_ws
    fn.argtypes = [C.c_void_p, C.POINTER(Params), C.c_int, C.c_int, C.c_int, C.c_void_p]
    fn.restype = C.c_int
    torch.backends.cuda.matmul.allow_tf32 = False
    records = []
    all_correct = True
    for dtype in args.dtype or ("fp16", "e4m3"):
        for name in args.case or CASES:
            if name == "v_colmajor" and dtype == "fp16":
                continue
            if name == "append" and dtype == "e4m3":
                continue  # The pinned forks expose FP16 append KV.
            case = cases[CASES[name].format(dtype=dtype)]
            selected = [
                next(
                    r
                    for r in routes
                    if r["repo"] == repo
                    and r["case_id"] == case["id"]
                    and r["spec"]["version"] == 3
                    and not r["spec"].get("package_profile")
                )
                for repo in ("vllm", "sglang")
            ]
            work = upstream.Workload(case, selected[0]["spec"])
            expected_o, expected_lse = reference(work)
            a = work.args[0]
            libs = [upstream.library(r["repo"], r["key"], "baseline") for r in selected]
            functions = [lambda f=f: upstream.call(f, a) for _, f in libs]
            functions.extend(
                [
                    lambda pingpong=x: launch(fn, a, dtype == "e4m3", pingpong)
                    for x in (False, True)
                ]
            )
            labels = ["vllm", "sglang", "ws_independent", "ws_pingpong"]
            if name == "paged_gather":
                functions.append(lambda: launch(fn, a, dtype == "e4m3", 2))
                labels.append("smallm_paged")
            original_cache = (
                tuple(t.clone() for t in work.cache_pairs[0])
                if case.get("append_kv")
                else None
            )
            record = {
                "strategy": name,
                "case": case,
                "upstream_routes": selected,
                "implementations": [],
            }
            for label, call in zip(labels, functions):
                if original_cache is not None:
                    for target, original in zip(work.cache_pairs[0], original_cache):
                        target.copy_(original)
                work.outputs[0].fill_(float("nan"))
                work.lse[0].fill_(float("nan"))
                call()
                torch.cuda.synchronize()
                entry = {
                    "implementation": label,
                    "output": error(work.outputs[0], expected_o),
                    "lse": error(work.lse[0], expected_lse),
                }
                if original_cache is not None:
                    entry["cache_equal"] = all(
                        torch.equal(target, expected)
                        for target, expected in zip(
                            work.cache_pairs[0], work.expected_cache
                        )
                    )
                print(case["id"], entry, flush=True)
                record["implementations"].append(entry)
            native = record["implementations"][:2]
            passes = []
            for item in record["implementations"][2:]:
                passed = (
                    item["output"]["finite"]
                    and item["lse"]["finite"]
                    and item.get("cache_equal", True)
                )
                for metric in ("rmse", "max_abs"):
                    passed &= (
                        item["output"][metric]
                        <= max(x["output"][metric] for x in native)
                        * (1.10 if metric == "rmse" else 1.35)
                        + 1e-6
                    )
                passed &= (
                    item["lse"]["max_abs"]
                    <= max(x["lse"]["max_abs"] for x in native) * 1.10 + 3e-6
                )
                item["correctness_pass"] = bool(passed)
                passes.append(bool(passed))
            record["correctness_pass"] = all(passes)
            all_correct &= record["correctness_pass"]
            if not args.skip_timing:
                for item, samples in zip(
                    record["implementations"], paired_times(functions, args.reps)
                ):
                    item["samples_us"] = samples
                    item["median_us"] = statistics.median(samples)
                    print(item["implementation"], item["median_us"], flush=True)
            if args.trace:
                for item, call in zip(record["implementations"], functions):
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    ) as prof:
                        call()
                        torch.cuda.synchronize()
                    item["kernels"] = sorted(
                        {
                            e.name
                            for e in prof.events()
                            if str(e.device_type).endswith("CUDA")
                        }
                    )
            records.append(record)
            args.output.write_text(
                json.dumps(
                    {
                        "device": torch.cuda.get_device_name(),
                        "cuda_version": torch.version.cuda,
                        "source_sha256": hashlib.sha256(
                            args.source.read_bytes()
                        ).hexdigest(),
                        "header_sha256": hashlib.sha256(
                            args.source.with_name(
                                "fa3_hopper_primitives.cuh"
                            ).read_bytes()
                        ).hexdigest(),
                        "math_sha256": hashlib.sha256(
                            args.source.with_name("fa3_ws_math.cuh").read_bytes()
                        ).hexdigest(),
                        "library_sha256": hashlib.sha256(
                            args.library.read_bytes()
                        ).hexdigest(),
                        "graph_reps": args.reps,
                        "cases": records,
                    },
                    indent=2,
                )
                + "\n"
            )
    return 0 if all_correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
