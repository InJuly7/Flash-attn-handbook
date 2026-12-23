"""D64 FP16 SS-PV with wait0 versus genuine QK/PV overlap."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import statistics

import torch
import benchmark as upstream
from benchmark_handwritten import error, paired_times
from benchmark_ws import reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    upstream.ROOT = args.matrix_root
    case_id = "b32-q512-k512-h32-d64-fp16-full-num_splits-1"
    case = next(
        c
        for c in json.loads((args.matrix_root / "shape_cases.json").read_text())[
            "cases"
        ]
        if c["id"] == case_id
    )
    routes = json.loads((args.matrix_root / "dispatch_cases.json").read_text())[
        "routes"
    ]
    selected = [
        next(
            r
            for r in routes
            if r["repo"] == repo
            and r["case_id"] == case_id
            and r["spec"]["version"] == 3
            and not r["spec"].get("package_profile")
        )
        for repo in ("vllm", "sglang")
    ]
    work = upstream.Workload(case, selected[0]["spec"])
    torch.backends.cuda.matmul.allow_tf32 = False
    expected_o, expected_lse = reference(work)
    libs = [upstream.library(r["repo"], r["key"], "baseline") for r in selected]
    lib = C.CDLL(str(args.library.resolve()), mode=C.RTLD_LOCAL)
    fn = lib.run_fa3_intra
    fn.argtypes = [C.c_void_p] * 5 + [C.c_int] * 5 + [C.c_void_p]
    fn.restype = C.c_int
    a = work.args[0]

    def launch(overlap):
        status = fn(
            a.q,
            a.k,
            a.v,
            a.o,
            a.lse,
            a.b,
            a.h,
            a.sq,
            a.sk,
            int(overlap),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"Intra-WG CUDA launch {status}")

    calls = [lambda f=f: upstream.call(f, a) for _, f in libs]
    calls.extend(lambda x=x: launch(x) for x in (False, True))
    result = {"case": case, "upstream_routes": selected, "implementations": []}
    for label, call in zip(("vllm", "sglang", "intra_wait0", "intra_wait1"), calls):
        work.outputs[0].fill_(float("nan"))
        work.lse[0].fill_(float("nan"))
        call()
        torch.cuda.synchronize()
        entry = {
            "implementation": label,
            "output": error(work.outputs[0], expected_o),
            "lse": error(work.lse[0], expected_lse),
        }
        print(entry, flush=True)
        result["implementations"].append(entry)
    native = result["implementations"][:2]
    for item in result["implementations"][2:]:
        item["correctness_pass"] = bool(
            item["output"]["finite"]
            and item["lse"]["finite"]
            and item["output"]["rmse"]
            <= max(x["output"]["rmse"] for x in native) * 1.1 + 1e-6
            and item["lse"]["max_abs"]
            <= max(x["lse"]["max_abs"] for x in native) + 3e-6
        )
    for item, samples in zip(result["implementations"], paired_times(calls, args.reps)):
        item["samples_us"] = samples
        item["median_us"] = statistics.median(samples)
        print(item["implementation"], item["median_us"], flush=True)
    if args.trace:
        for item, call in zip(result["implementations"], calls):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                call()
                torch.cuda.synchronize()
            item["kernels"] = sorted(
                {e.name for e in prof.events() if str(e.device_type).endswith("CUDA")}
            )
    result["correctness_pass"] = all(
        i["correctness_pass"] for i in result["implementations"][2:]
    )
    args.output.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "cuda_version": torch.version.cuda,
                "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "header_sha256": hashlib.sha256(
                    args.source.with_name("fa3_hopper_primitives.cuh").read_bytes()
                ).hexdigest(),
                "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
                "graph_reps": args.reps,
                "cases": [result],
            },
            indent=2,
        )
        + "\n"
    )
    return 0 if result["correctness_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
