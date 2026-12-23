"""Compile native SM80 forward objects and compare their original/styled SASS."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import fcntl
from pathlib import Path
import subprocess

from audit_matrix import compare
from build_matrix import compile_flags, compiler_parallelism

ROOT = Path(__file__).resolve().parent


def compile_native(entry, side, target):
    repo = entry["repo"]
    source = ROOT / repo / side / entry["file"]
    version = int(entry["version"][-1])
    obj = (
        ROOT
        / repo
        / "native"
        / side
        / target
        / entry["version"]
        / (entry["file"].replace("/", "_").removesuffix(".cu") + ".o")
    )
    obj.parent.mkdir(parents=True, exist_ok=True)
    with obj.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if obj.exists():
            return obj
        flags = compile_flags(repo, version, side) + compiler_parallelism(repo, version, entry["file"])
        flags = [f"-arch={target}" if flag.startswith("-arch=") else flag for flag in flags]
        temporary = obj.with_suffix(".tmp.o")
        cmd = ["nice", "-n", "10", *flags, "-c", str(source), "-o", str(temporary)]
        with obj.with_suffix(".log").open("w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(str(obj.with_suffix(".log")))
        temporary.replace(obj)
    return obj


def process(entry, target):
    try:
        baseline, styled = (compile_native(entry, side, target) for side in ("baseline", "styled"))
        rel = baseline.relative_to(ROOT / entry["repo"] / "native" / "baseline")
        result = compare((entry["repo"], rel, baseline, styled))
        result.update(source=entry["file"], version=entry["version"], target=target)
        return result
    except Exception as error:
        return {
            "repo": entry["repo"],
            "version": entry["version"],
            "source": entry["file"],
            "target": target,
            "error": repr(error),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--arch", choices=("sm80", "sm100"), default="sm80")
    parser.add_argument("--version", choices=("fa2", "fa3"))
    parser.add_argument("--repo", choices=("vllm", "sglang"))
    parser.add_argument("--match", default="")
    parser.add_argument("--exclude-match", action="append", default=[])
    parser.add_argument("--retry", action="store_true", help="re-audit an explicitly selected existing pair")
    args = parser.parse_args()
    target = "sm_80" if args.arch == "sm80" else "sm_100a"
    inventory = json.loads((ROOT / "dispatch_inventory.json").read_text())["entries"]
    output = ROOT / "native_results.jsonl"
    completed = (
        {
            (r["repo"], r["source"], r["target"])
            for r in (json.loads(l) for l in output.read_text().splitlines())
            if not r.get("error")
        }
        if output.exists()
        else set()
    )
    entries = [
        r
        for r in inventory
        if r["arch"] == args.arch
        and not r["aggregate_includes"]
        and (not args.version or r["version"] == args.version)
        and (not args.repo or r["repo"] == args.repo)
        and args.match in r["file"]
        and not any(token in r["file"] for token in args.exclude_match)
        and (args.retry or (r["repo"], r["file"], target) not in completed)
    ]
    print("native compile pairs", len(entries), target, flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(process, r, target) for r in entries]
        for future in as_completed(futures):
            record = future.result()
            with output.open("a") as log:
                log.write(json.dumps(record) + "\n")
            print(
                record["repo"],
                record["source"],
                record.get("identical_sass"),
                record.get("error", ""),
                flush=True,
            )


if __name__ == "__main__":
    main()
