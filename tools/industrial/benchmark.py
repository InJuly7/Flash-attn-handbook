"""Run original/handbook CUDA libraries on identical input; record real kernel traces."""

import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time
import torch

ROOT = Path(__file__).resolve().parent
# CuTe's direct TMA descriptor construction references the CUDA driver API.
# Make the real driver visible to both separately loaded libraries.
CUDA_DRIVER = C.CDLL("libcuda.so.1", mode=C.RTLD_GLOBAL)
PTR_NAMES = "q k v o lse o_partial lse_partial stream cu_q cu_k used_k page_table metadata q_descale k_descale v_descale".split()
INT_NAMES = "b sq sk h hk d dv d_rounded dv_rounded total_q total_k causal local window_left window_right splits page_size num_pages pages_per_batch num_sm varlen v_colmajor".split()
STRIDE_NAMES = (
    "q_batch q_row q_head k_batch k_row k_head v_batch v_row v_head v_dim o_batch o_row o_head".split()
)


class Args(C.Structure):
    _fields_ = (
        [(x, C.c_void_p) for x in PTR_NAMES]
        + [(x, C.c_int) for x in INT_NAMES]
        + [("scale", C.c_float), ("softcap", C.c_float)]
        + [(x, C.c_int64) for x in STRIDE_NAMES]
        + [(x, C.c_void_p) for x in ("block_count", "block_offset", "column_count", "column_index")]
        + [(x, C.c_int) for x in ("sparse_num_rows", "sparse_nnz_s", "sparse_nnz_v")]
        + [("k_new", C.c_void_p), ("v_new", C.c_void_p), ("new_len", C.c_int)]
        + [
            (x, C.c_int64)
            for x in ("knew_batch", "knew_row", "knew_head", "vnew_batch", "vnew_row", "vnew_head")
        ]
    )


def ptr(x):
    return x.data_ptr() if x is not None else 0


def shape_strides(t):
    if t.ndim == 4:
        return int(t.stride(0)), int(t.stride(1)), int(t.stride(2)), int(t.stride(3))
    assert t.ndim == 3
    return 0, int(t.stride(0)), int(t.stride(1)), int(t.stride(2))


def cuda_i32(x):
    return torch.tensor(x, device="cuda", dtype=torch.int32)


class Workload:
    def __init__(self, case, spec):
        self.case = case
        b, sq, sk, h, d, dv = (
            case[x] for x in ("batch", "seqlen_q", "seqlen_k", "heads", "head_dim", "head_dim_v")
        )
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "e4m3": torch.float8_e4m3fn}[case["dtype"]]
        self.out_dtype = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
        padded = (d + 7) // 8 * 8 if spec["version"] == 2 else d
        gen = torch.Generator(device="cuda").manual_seed(131 + sum(map(ord, case["id"])))

        def inputs(shape):
            x = torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen)
            return x.to(dtype)

        self.q_dense = inputs((b, sq, h, padded))
        self.k_dense = inputs((b, sk, h, padded))
        self.v_dense = inputs((b, sk, h, padded if spec["version"] == 2 else dv))
        if padded != d:
            self.q_dense[..., d:] = 0
            self.k_dense[..., d:] = 0
            self.v_dense[..., d:] = 0
        self.q_lengths = [sq] * b
        self.k_lengths = [sk] * b
        q, k, v = self.q_dense, self.k_dense, self.v_dense
        cuq = cuk = used_k = page_table = None
        page = case.get("page_size", 0)
        append = case.get("append_kv", 0)
        knew = vnew = None
        self.expected_cache = None
        if append:
            assert spec["version"] == 3 and not case.get("varlen") and append < sk
            knew, vnew = k[:, -append:].contiguous(), v[:, -append:].contiguous()
            k, v = k.clone(), v.clone()
            k[:, -append:] = 0
            v[:, -append:] = 0
            self.expected_cache = (self.k_dense, self.v_dense)
        if case.get("v_colmajor"):
            v = v.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        if case.get("varlen"):
            self.q_lengths = [max(1, sq - (i * 13) % max(sq, 1)) for i in range(b)]
            self.k_lengths = [max(1, sk - (i * 29) % max(sk, 1)) for i in range(b)]
            cuq = cuda_i32([0] + list(torch.tensor(self.q_lengths).cumsum(0).tolist()))
            cuk = cuda_i32([0] + list(torch.tensor(self.k_lengths).cumsum(0).tolist()))
            q = torch.cat([q[i, :n] for i, n in enumerate(self.q_lengths)])
            k = torch.cat([k[i, :n] for i, n in enumerate(self.k_lengths)])
            v = torch.cat([v[i, :n] for i, n in enumerate(self.k_lengths)])
        if page:
            assert not case.get("varlen") and sk % page == 0
            pages_per_batch = sk // page
            perm = torch.randperm(b * pages_per_batch, device="cuda", generator=gen)
            inverse = torch.argsort(perm)

            def reorder_pages(tensor):
                pages = tensor.reshape(-1, page, h, tensor.shape[-1])
                # CUDA advanced indexing is unavailable for float8 in some
                # PyTorch releases. Reorder the original bytes exactly.
                if dtype == torch.float8_e4m3fn:
                    return pages.view(torch.uint8)[perm].contiguous().view(dtype)
                return pages[perm].contiguous()

            k = reorder_pages(k)
            v = reorder_pages(v)
            if append:
                self.expected_cache = tuple(reorder_pages(t) for t in self.expected_cache)
            page_table = inverse.reshape(b, pages_per_batch).to(torch.int32)
            used_k = cuda_i32(self.k_lengths)
        elif case.get("force_split"):
            used_k = cuda_i32(self.k_lengths)
        if append:
            used_k = cuda_i32([sk - append] * b)
        self.tensors = [q, k, v, cuq, cuk, used_k, page_table]
        cache_pairs = [(k, v), (k, v)]
        if append:
            cache_pairs = [(k, v), (k.clone(), v.clone())]
            self.tensors.extend([knew, vnew, *cache_pairs[1]])
        self.cache_pairs = cache_pairs
        sparse_tensors = None
        if case.get("sparse"):
            rows = (sq + 63) // 64
            nnz_s = case["sparse_blocks"]
            selected_columns = torch.arange(
                64 * nnz_s, sk, case.get("sparse_stride", 1), device="cuda", dtype=torch.int32
            )
            nnz_v = selected_columns.numel()
            block_count = torch.full((b, h, rows), nnz_s, dtype=torch.int32, device="cuda")
            column_count = torch.full((b, h, rows), nnz_v, dtype=torch.int32, device="cuda")
            block_offset = torch.arange(nnz_s, device="cuda", dtype=torch.int32).mul(64).repeat(b, h, rows, 1)
            column_index = selected_columns.repeat(b, h, rows, 1)
            sparse_tensors = [block_count, block_offset, column_count, column_index]
            self.tensors.extend(sparse_tensors)
        out_dim = padded if spec["version"] == 2 else dv
        outshape = (*q.shape[:-1], out_dim)
        self.outputs = [
            torch.full(outshape, float("nan"), device="cuda", dtype=self.out_dtype) for _ in range(2)
        ]
        self.lse = [
            torch.full(
                (h, sum(self.q_lengths)) if cuq is not None else (b, h, sq), float("nan"), device="cuda"
            )
            for _ in range(2)
        ]
        self.partial = []
        self.partial_lse = []
        splits = case.get("num_splits", 1)
        for _ in range(2):
            self.partial.append(
                torch.empty((splits, b, h, sq, spec["dim_v"]), device="cuda") if splits > 1 else None
            )
            self.partial_lse.append(torch.empty((splits, b, h, sq), device="cuda") if splits > 1 else None)
        self.meta = [
            torch.zeros(8 * ((b + 3) // 4 * 4) + 8, dtype=torch.int32, device="cuda") for _ in range(2)
        ]
        descales = torch.ones((b, h), device="cuda", dtype=torch.float32)
        self.tensors.append(descales)
        self.args = []
        for side in range(2):
            a = Args()
            k, v = cache_pairs[side]
            for name, t in [
                ("q", q),
                ("k", k),
                ("v", v),
                ("o", self.outputs[side]),
                ("lse", self.lse[side]),
                ("o_partial", self.partial[side]),
                ("lse_partial", self.partial_lse[side]),
                ("cu_q", cuq),
                ("cu_k", cuk),
                ("used_k", used_k),
                ("page_table", page_table),
                ("metadata", self.meta[side]),
                ("q_descale", descales),
                ("k_descale", descales),
                ("v_descale", descales),
            ]:
                setattr(a, name, ptr(t))
            if sparse_tensors:
                for name, t in zip(
                    ("block_count", "block_offset", "column_count", "column_index"), sparse_tensors
                ):
                    setattr(a, name, ptr(t))
                a.sparse_num_rows = rows
                a.sparse_nnz_s = nnz_s
                a.sparse_nnz_v = nnz_v
            if append:
                a.k_new, a.v_new, a.new_len = ptr(knew), ptr(vnew), append
                for prefix, tensor in (("knew", knew), ("vnew", vnew)):
                    for field, value in zip(("batch", "row", "head"), shape_strides(tensor)):
                        setattr(a, prefix + "_" + field, value)
            a.stream = torch.cuda.current_stream().cuda_stream
            a.b = b
            a.sq = sq
            a.sk = sk
            a.h = h
            a.hk = h
            a.d = padded
            a.dv = out_dim
            a.d_rounded = spec["dim"]
            a.dv_rounded = spec["dim_v"]
            a.total_q = sum(self.q_lengths)
            a.total_k = sum(self.k_lengths)
            a.causal = int(case["causal"] and not (spec["version"] == 2 and sq == 1))
            a.local = int(not a.causal and "window_left" in case)
            a.window_left = case.get("window_left", -1)
            a.window_right = 0 if a.causal else case.get("window_right", -1)
            a.splits = splits
            a.page_size = page
            a.num_pages = b * sk // page if page else 0
            a.pages_per_batch = sk // page if page else 0
            a.num_sm = torch.cuda.get_device_properties(0).multi_processor_count
            a.varlen = int(cuq is not None or used_k is not None)
            a.v_colmajor = int(case.get("v_colmajor", False))
            a.scale = 1 / math.sqrt(d)
            a.softcap = case.get("softcap", 0)
            for prefix, t in [("q", q), ("k", k), ("v", v), ("o", self.outputs[side])]:
                for field, value in zip(("batch", "row", "head", "dim"), shape_strides(t)):
                    if field == "dim" and prefix != "v":
                        continue
                    setattr(a, prefix + "_" + field, int(value))
            self.args.append(a)

    def reference(self, side):
        # Float32 reference on sampled rows/heads; full output is compared A/B.
        case = self.case
        result = []
        q_offset = 0
        for b, (nq, nk) in enumerate(zip(self.q_lengths, self.k_lengths)):
            if b not in (0, case["batch"] - 1):
                q_offset += nq
                continue
            for h in sorted({0, case["heads"] - 1}):
                rows = sorted({0, min(1, nq - 1), nq // 2, nq - 1})
                q = self.q_dense[b, rows, h, :].float()
                k = self.k_dense[b, :nk, h, :].float()
                v = self.v_dense[b, :nk, h, :].float()
                score = (q @ k.T) / math.sqrt(case["head_dim"])
                if case.get("softcap"):
                    cap = case["softcap"]
                    score = torch.tanh(score / cap) * cap
                row = torch.tensor(rows, device="cuda")[:, None]
                col = torch.arange(nk, device="cuda")[None, :]
                diagonal = row + nk - nq
                allowed = torch.ones_like(score, dtype=torch.bool)
                if case["causal"]:
                    allowed &= col <= diagonal
                if "window_left" in case:
                    allowed &= (col >= diagonal - case["window_left"]) & (
                        col <= diagonal + case["window_right"]
                    )
                if case.get("sparse_stride", 1) > 1:
                    boundary = 64 * case["sparse_blocks"]
                    allowed &= (col < boundary) | ((col - boundary) % case["sparse_stride"] == 0)
                score = score.masked_fill(~allowed, float("-inf"))
                prob = torch.softmax(score, dim=-1).nan_to_num()
                expected = prob @ v
                if self.outputs[side].ndim == 3:
                    actual = self.outputs[side][[q_offset + r for r in rows], h, :].float()
                else:
                    actual = self.outputs[side][b, rows, h, :].float()
                err = (actual - expected).abs()
                result.append((float(err.max()), float(err.mean()), float(expected.abs().max())))
            q_offset += nq
        return {
            "max_abs": max(x[0] for x in result),
            "mean_abs": statistics.mean(x[1] for x in result),
            "reference_max": max(x[2] for x in result),
            "sample_heads": len(result),
        }


def library(repo, key, side):
    folder = "build_release" if key.startswith("fa3-") else "build"
    lib = C.CDLL(str(ROOT / repo / folder / side / "libs" / (key + ".so")), mode=C.RTLD_LOCAL)
    f = lib.run_forward
    f.argtypes = [C.POINTER(Args)]
    f.restype = C.c_int
    return lib, f


def call(f, a):
    # CUDA Graph capture uses a different current stream. Set it at every launch.
    a.stream = torch.cuda.current_stream().cuda_stream
    ret = f(C.byref(a))
    if ret:
        raise RuntimeError(f"CUDA launch error: {ret}")


def timings(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    mode = "cuda_event"
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(reps):
                fn()
        run = graph.replay
        mode = "cuda_event_graph"
    except RuntimeError:

        def run():
            for _ in range(reps):
                fn()

    values = []
    for _ in range(7):
        start.record()
        run()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000 / reps)
    return mode, values


def trace(f, a):
    names = []
    for _ in range(3):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            call(f, a)
            torch.cuda.synchronize()
        names = sorted({event.name for event in prof.events() if str(event.device_type).endswith("CUDA")})
        if names:
            break
    return names


def compare(case, route, profile=True, reps=20, shared_timing=False):
    repo, key = route["repo"], route["key"]
    spec = route["spec"]
    work = Workload(case, spec)
    loaded = [library(repo, key, s) for s in ("baseline", "styled")]
    funcs = [x[1] for x in loaded]
    for i, f in enumerate(funcs):
        call(f, work.args[i])
        torch.cuda.synchronize()
    refs = [work.reference(i) for i in range(2)]
    o0, o1 = [x.float() for x in work.outputs]
    finite = bool(torch.isfinite(o0).all().item() and torch.isfinite(o1).all().item())
    diff = (o0 - o1).abs()
    max_diff = float(diff.max())
    same = bool(torch.equal(o0, o1))
    threshold = 0.05 if case["dtype"] == "e4m3" else 0.015 if case["dtype"] == "bf16" else 0.005
    valid = (
        finite
        and max_diff <= threshold
        and all(x["max_abs"] <= threshold + 0.03 * x["reference_max"] for x in refs)
    )
    result = {
        "case_id": case["id"],
        "repo": repo,
        "key": key,
        "correct": valid,
        "finite": finite,
        "bit_equal": same,
        "max_ab_abs": max_diff,
        "references": refs,
    }
    if work.expected_cache is not None:
        # The output can be correct even if the appended cache is not stored.
        # Check both sides' entire physical cache, including shuffled pages.
        cache_equal = [
            all(torch.equal(t, expected) for t, expected in zip(pair, work.expected_cache))
            for pair in work.cache_pairs
        ]
        result["cache_equal"] = cache_equal
        valid = valid and all(cache_equal)
        result["correct"] = valid
    if not valid:
        return result
    # AB alternation on the same GPU context. Compare median of two independent blocks per side.
    measurements = [[], []]
    modes = [set(), set()]
    for i in (0, 1, 1, 0):
        mode, values = timings(lambda i=i: call(funcs[i], work.args[0 if shared_timing else i]), reps=reps)
        measurements[i].extend(values)
        modes[i].add(mode)
    medians = [statistics.median(x) for x in measurements]
    result.update(
        {
            "baseline_us": medians[0],
            "styled_us": medians[1],
            "time_change_percent": 100 * (medians[1] / medians[0] - 1),
            "samples_us": measurements,
            "timing_modes": [sorted(x) for x in modes],
            "graph_reps": reps,
            "timing_same_buffers": shared_timing,
        }
    )
    if profile:
        result["kernels"] = [trace(funcs[i], work.args[i]) for i in range(2)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repo", choices=["vllm", "sglang"])
    parser.add_argument("--version", type=int, choices=[2, 3])
    parser.add_argument("--match", default="")
    parser.add_argument("--case-id", help="run one exact input case")
    parser.add_argument("--force", action="store_true", help="rerun the selected cases even if validated")
    parser.add_argument("--exclude-dtype", choices=["fp16", "bf16", "e4m3"])
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument(
        "--retry-timing",
        action="store_true",
        help="repeat correct cases with >3%% timing variation or incomplete profiler traces",
    )
    parser.add_argument(
        "--retry-append", action="store_true", help="verify cache writes for existing append cases"
    )
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(131)
    cases = {x["id"]: x for x in json.loads((ROOT / "shape_cases.json").read_text())["cases"]}
    routes = json.loads((ROOT / "dispatch_cases.json").read_text())["routes"]
    path = ROOT / "benchmark_results.jsonl"
    journal = ROOT / "benchmark_in_progress.json"
    if journal.exists():
        # An upstream CHECK_CUDA/host assert can terminate the entire process.
        # Preserve the failed case and continue with the other workloads.
        record = json.loads(journal.read_text())
        record.update(correct=False, error="benchmark process exited during the previous launch")
        with path.open("a") as out:
            out.write(json.dumps(record) + "\n")
        journal.unlink()
    previous = (
        {
            (x["repo"], x["key"], x["case_id"]): x
            for x in (json.loads(l) for l in path.read_text().splitlines())
        }
        if path.exists()
        else {}
    )
    done = set()
    for identity, record in previous.items():
        if args.force:
            continue
        if not record.get("correct"):
            if not args.retry_failed:
                done.add(identity)
            continue
        if args.retry_timing and (
            abs(record.get("time_change_percent", 0)) > 3
            or not all(record.get("kernels", [[], []]))
            or record["kernels"][0] != record["kernels"][1]
        ):
            continue
        if args.retry_append and identity[1].endswith("-append") and "cache_equal" not in record:
            continue
        done.add(identity)
    status = ROOT / "build_status.jsonl"
    complete = set()
    if status.exists():
        for line in status.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A build worker may be appending the final line.
                continue
            if record["status"] == "pass":
                complete.add((record["repo"], record["key"], record["side"]))
    ready = []
    for r in routes:
        if args.repo and r["repo"] != args.repo:
            continue
        if args.version and r["spec"]["version"] != args.version:
            continue
        if args.match not in r["key"]:
            continue
        if args.case_id and r["case_id"] != args.case_id:
            continue
        if args.exclude_dtype and cases[r["case_id"]]["dtype"] == args.exclude_dtype:
            continue
        if (r["repo"], r["key"], r["case_id"]) in done:
            continue
        folder = "build_release" if r["key"].startswith("fa3-") else "build"
        if all(
            (r["repo"], r["key"], v) in complete
            and (ROOT / r["repo"] / folder / v / "libs" / (r["key"] + ".so")).is_file()
            for v in ("baseline", "styled")
        ):
            ready.append(r)

    def priority(route):
        c = cases[route["case_id"]]
        return c["batch"] * c["heads"] * c["seqlen_q"] * c["seqlen_k"]

    ready.sort(key=priority)
    print("ready cases", len(ready), flush=True)
    if args.limit:
        ready = ready[: args.limit]
    for route in ready:
        case = cases[route["case_id"]]
        journal.write_text(
            json.dumps({"case_id": case["id"], "repo": route["repo"], "key": route["key"]}) + "\n"
        )
        try:
            old = previous.get((route["repo"], route["key"], route["case_id"]), {})
            # Short kernels may have a few percent variation in a short event
            # window. Retest outliers with an approximately 2 ms graph.
            reps = 20
            shared_timing = False
            if args.retry_timing and abs(old.get("time_change_percent", 0)) > 3:
                reps = max(20, min(200, math.ceil(2000 / old["baseline_us"])))
                # Isolate execution time from output/cache address placement.
                # Independent output and append-cache correctness was checked above.
                shared_timing = True
            result = compare(case, route, not args.no_trace, reps=reps, shared_timing=shared_timing)
        except Exception as e:
            result = {
                "case_id": case["id"],
                "repo": route["repo"],
                "key": route["key"],
                "correct": False,
                "error": repr(e),
            }
        with path.open("a") as out:
            out.write(json.dumps(result) + "\n")
        journal.unlink()
        print(
            result["repo"],
            result["key"],
            result["case_id"],
            result.get("correct"),
            result.get("time_change_percent"),
            result.get("error", ""),
            flush=True,
        )
        if result.get("error") and "CUDA" in result["error"]:
            break


if __name__ == "__main__":
    main()
