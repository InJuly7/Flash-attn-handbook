"""Recover actual CUDA kernel names when PyTorch Kineto omits a trace."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run_one(repo, key, case_id, side):
    import torch
    from benchmark import Workload, library, call

    cases = json.loads((ROOT / "shape_cases.json").read_text())["cases"]
    routes = json.loads((ROOT / "dispatch_cases.json").read_text())["routes"]
    case = next(c for c in cases if c["id"] == case_id)
    route = next(r for r in routes if (r["repo"], r["key"], r["case_id"]) == (repo, key, case_id))
    work = Workload(case, route["spec"])
    _, forward = library(repo, key, side)
    args = work.args[int(side == "styled")]
    call(forward, args)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    call(forward, args)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def profile(record, side):
    output = ROOT / "ncu_traces"
    output.mkdir(exist_ok=True)
    digest = hashlib.sha256((record["repo"] + record["key"] + record["case_id"]).encode()).hexdigest()[:20]
    log = output / f"{digest}-{side}.csv"
    command = [
        "ncu",
        "--target-processes",
        "application-only",
        "--profile-from-start",
        "off",
        "--metrics",
        "gpu__time_duration.sum",
        "--csv",
        "--page",
        "raw",
        "--print-kernel-base",
        "demangled",
        "--log-file",
        str(log),
        sys.executable,
        str(Path(__file__)),
        "--one",
        record["repo"],
        record["key"],
        record["case_id"],
        side,
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=240)
    if result.returncode:
        raise RuntimeError(f"NCU {side} failed: {result.stderr[-500:]}; report={log}")
    lines = log.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if '"Kernel Name"' in line)
    names = sorted({row["Kernel Name"] for row in csv.DictReader(lines[index:]) if row.get("Kernel Name")})
    if not names:
        raise ValueError(f"NCU returned no kernel names: {log}")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", nargs=4, metavar=("REPO", "KEY", "CASE", "SIDE"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.one:
        run_one(*args.one)
        return
    path = ROOT / "benchmark_results.jsonl"
    latest = {
        (r["repo"], r["key"], r["case_id"]): r for r in (json.loads(l) for l in path.read_text().splitlines())
    }
    missing = [
        r
        for r in latest.values()
        if r.get("correct") and (not all(r.get("kernels", [[], []])) or r["kernels"][0] != r["kernels"][1])
    ]
    if args.limit:
        missing = missing[: args.limit]
    print("missing traces", len(missing), flush=True)
    for record in missing:
        try:
            kernels = [profile(record, side) for side in ("baseline", "styled")]
            record.update(kernels=kernels, trace_backend="ncu")
            with path.open("a") as out:
                out.write(json.dumps(record) + "\n")
            print(record["repo"], record["key"], record["case_id"], kernels[0] == kernels[1], flush=True)
        except Exception as error:
            print(record["repo"], record["key"], record["case_id"], repr(error), flush=True)
            # Keep the recorded measured output and timing even when the external profiler fails.
            break


if __name__ == "__main__":
    main()
