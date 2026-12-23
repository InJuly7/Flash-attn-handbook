"""A/B selected Hopper MHA shapes against the pinned vLLM/SGLang kernels."""

import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import torch

import benchmark as upstream

CASES = (
    "b9-q64-k128-h16-d128-{dtype}-causal-num_splits-1",
    "b9-q256-k512-h16-d128-{dtype}-full-num_splits-1",
    "b4-q1-k4096-h16-d128-{dtype}-causal-num_splits-4-force_split-True",
)


def handwritten_library(path):
    lib = C.CDLL(str(path), mode=C.RTLD_LOCAL)
    fn = lib.run_fa3_cuda
    fn.argtypes = [C.c_void_p] * 7 + [C.c_int] * 7 + [C.c_void_p] * 4
    fn.restype = C.c_int
    return lib, fn


def launch(fn, a, fp8):
    stream = torch.cuda.current_stream().cuda_stream
    code = fn(a.q, a.k, a.v, a.o, a.lse, a.o_partial, a.lse_partial,
              a.b, a.h, a.sq, a.sk, a.splits, int(fp8), a.causal,
              a.q_descale, a.k_descale, a.v_descale, stream)
    if code:
        raise RuntimeError(f"Handwritten CUDA launch failed: {code}")


def reference(work):
    q, k, v = (x.float().transpose(1, 2) for x in (work.q_dense, work.k_dense, work.v_dense))
    score = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    row = torch.arange(q.shape[-2], device="cuda")[:, None]
    col = torch.arange(k.shape[-2], device="cuda")[None, :]
    if work.case["causal"]:
        score.masked_fill_(col > row + k.shape[-2] - q.shape[-2], -math.inf)
    return (score.softmax(-1) @ v).transpose(1, 2), torch.logsumexp(score, -1)


def error(actual, expected):
    diff = actual.float() - expected.float()
    return {
        "max_abs": float(diff.abs().max()),
        "rmse": float(diff.square().mean().sqrt()),
        "finite": bool(torch.isfinite(actual).all()),
    }


def paired_times(functions, reps):
    graphs = []
    for fn in functions:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(reps):
                fn()
        graphs.append(graph)
    times = [[] for _ in graphs]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for sample in range(9):
        order = range(len(graphs)) if sample % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            start.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            times[i].append(start.elapsed_time(end) * 1000 / reps)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=["fp16", "e4m3"], action="append")
    parser.add_argument("--case", choices=["prefill", "long-prefill", "decode"], action="append")
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    upstream.ROOT = args.matrix_root
    cases = json.loads((args.matrix_root / "shape_cases.json").read_text())["cases"]
    routes = json.loads((args.matrix_root / "dispatch_cases.json").read_text())["routes"]
    cases = {c["id"]: c for c in cases}
    lib, kernel = handwritten_library(args.library)
    results = []
    all_correct = True
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in args.dtype or ("fp16", "e4m3"):
        for name, template in zip(("prefill", "long-prefill", "decode"), CASES):
            if args.case and name not in args.case:
                continue
            case = cases[template.format(dtype=dtype)]
            selected = [r for r in routes if r["case_id"] == case["id"] and r["spec"]["version"] == 3]
            selected = [next(r for r in selected if r["repo"] == repo and not r["spec"].get("package_profile"))
                        for repo in ("vllm", "sglang")]
            work = upstream.Workload(case, selected[0]["spec"])
            expected_o, expected_lse = reference(work)
            funcs = [(upstream.library(r["repo"], r["key"], "baseline"), r) for r in selected]
            # All three implementations reuse the exact Q/K/V and output/workspace addresses.
            a = work.args[0]
            calls = [lambda f=f: upstream.call(f, a) for (_, f), _ in funcs]
            calls.append(lambda: launch(kernel, a, dtype == "e4m3"))
            record = {"case": case, "upstream_routes": selected, "implementations": []}
            out = work.outputs[0]
            lse = work.lse[0]
            outputs = []
            for label, fn in zip(("vllm", "sglang", "cuda"), calls):
                out.fill_(float("nan"))
                lse.fill_(float("nan"))
                fn()
                torch.cuda.synchronize()
                actual = out.clone()
                outputs.append(actual)
                entry = {"implementation": label, "output": error(actual, expected_o),
                         "lse": error(lse, expected_lse)}
                record["implementations"].append(entry)
                print(case["id"], entry, flush=True)
            for i in range(2):
                record["implementations"][i]["against_cuda"] = error(outputs[i], outputs[2])
            native = record["implementations"][:2]
            cuda = record["implementations"][2]
            correct = all(cuda[k]["finite"] for k in ("output", "lse"))
            for metric in ("rmse", "max_abs"):
                # Different tile orders change rounding, especially FP8 P.
                bound = max(x["output"][metric] for x in native) * (1.05 if metric == "rmse" else 1.25) + 1e-6
                correct &= cuda["output"][metric] <= bound
            correct &= cuda["lse"]["max_abs"] <= max(x["lse"]["max_abs"] for x in native) + 2e-6
            record["correctness_pass"] = bool(correct)
            all_correct &= correct
            if not args.skip_timing:
                for entry, samples in zip(record["implementations"], paired_times(calls, args.reps)):
                    entry["samples_us"] = samples
                    entry["median_us"] = statistics.median(samples)
                    print(entry["implementation"], entry["median_us"], flush=True)
                ref_us = min(x["median_us"] for x in native)
                record["relative_to_fastest_upstream"] = cuda["median_us"] / ref_us
            if args.trace:
                for entry, fn in zip(record["implementations"], calls):
                    with torch.profiler.profile(activities=[
                        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
                    ]) as prof:
                        fn()
                        torch.cuda.synchronize()
                    entry["kernels"] = sorted({event.name for event in prof.events()
                                               if str(event.device_type).endswith("CUDA")})
            results.append(record)
            args.output.write_text(json.dumps({
                "device": torch.cuda.get_device_name(),
                "cuda_version": torch.version.cuda,
                "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
                "graph_reps": args.reps,
                "cases": results,
            }, indent=2) + "\n")
    return 0 if all_correct else 1


if __name__ == "__main__":
    sys.exit(main())
