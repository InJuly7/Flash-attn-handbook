"""Benchmark completed libraries during a long build; retain each result on disk."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def running(pid):
    try:
        os.kill(pid, 0)
        status = Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0]
        return status != "Z"
    except (OSError, IndexError):
        return False


def run(script, *args):
    with (ROOT / (script + ".log")).open("a") as log:
        subprocess.run(
            [sys.executable, str(ROOT / (script + ".py")), *args],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pids", type=int, nargs="+")
    parser.add_argument("--interval", type=int, default=45)
    parser.add_argument("--audit-jobs", type=int, default=4)
    parser.add_argument("--exclude-dtype", choices=["fp16", "bf16", "e4m3"])
    args = parser.parse_args()
    benchmark_args = ["--exclude-dtype", args.exclude_dtype] if args.exclude_dtype else []
    while True:
        # Separate CPU-only disassembly from the GPU measurements. Multiple
        # concurrent benchmark processes would invalidate timing comparisons.
        run("benchmark", *benchmark_args)
        run("audit_matrix", "--jobs", str(args.audit_jobs))
        if not any(running(pid) for pid in args.pids):
            run("benchmark", *benchmark_args, "--retry-timing", "--retry-append")
            if shutil.which("ncu"):
                run("ncu_trace")
            run("audit_matrix", "--jobs", str(args.audit_jobs))
            run("resource_deltas")
            run("verify_build_flags")
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
