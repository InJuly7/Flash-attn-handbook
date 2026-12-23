"""Compile independent forward lessons and optionally run their reference checks."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run_one(lesson, args):
    source = ROOT / lesson["path"]
    target = args.arch or lesson["target"]
    output = args.output_dir / lesson["id"]
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / ("demo" if args.run else "demo.cubin")
    flags = ["-std=c++17", "-O3", "-UNDEBUG", "-arch=" + target, "-Xptxas=-v"]
    if lesson.get("cutlass"):
        flags.extend(["-I", str(args.cutlass_path / "include")])
    if not args.run:
        flags.append("-cubin")
    flags.extend(lesson.get("flags", []))
    command = [args.nvcc, *flags, str(source), "-o", str(artifact)]
    with (output / "compile.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    record = {
        "id": lesson["id"],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "target": target,
        "compile": "pass" if result.returncode == 0 else "fail",
        "runs": [],
    }
    if lesson.get("dependencies"):
        record["dependencies"] = {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in lesson["dependencies"]}
    if args.run and result.returncode == 0:
        for i, case in enumerate(lesson.get("cases", [[]])):
            with (output / f"run-{i}.log").open("w") as log:
                try:
                    result = subprocess.run([str(artifact), *map(str, case)], stdout=log,
                                            stderr=subprocess.STDOUT, timeout=args.timeout)
                    status = "pass" if result.returncode == 0 else "fail"
                except subprocess.TimeoutExpired:
                    status = "timeout"
            record["runs"].append({"args": case, "status": status})
    print(f'{lesson["id"]}: {record["compile"]}, runs {record["runs"]}', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", action="append", help="stable lesson ID; repeat to select several")
    parser.add_argument("--nvcc", default=shutil.which("nvcc") or str(Path.home() / ".local/opt/cuda-13.0/bin/nvcc"))
    parser.add_argument("--cutlass-path", type=Path, default=Path(os.environ.get(
        "CUTLASS_PATH", ROOT.parent / "cutlass-handbook/third-party/cutlass")))
    parser.add_argument("--arch", choices=["sm_80", "sm_90", "sm_90a"], help="compatible compilation target override")
    parser.add_argument("--run", action="store_true", help="compile executable and run correctness checks")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "codex-output/verification/local")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lessons = json.loads((ROOT / "curriculum.json").read_text())["lessons"]
    if args.id:
        known = {lesson["id"] for lesson in lessons}
        if set(args.id) - known:
            parser.error(f"unknown IDs: {set(args.id) - known}")
        lessons = [lesson for lesson in lessons if lesson["id"] in args.id]
    for lesson in lessons:
        if args.arch and args.arch != lesson["target"] and lesson["target"] != "sm_80":
            parser.error(f'{args.arch} is not the declared target of {lesson["id"]}')
        if lesson.get("cutlass") and not (args.cutlass_path / "include/cute/tensor.hpp").is_file():
            parser.error("provide CUTLASS headers with --cutlass-path")
    # GPU test cases are serial to preserve meaningful timings in existing demos.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if args.run else args.jobs) as executor:
        records = list(executor.map(lambda lesson: run_one(lesson, args), lessons))
    version = subprocess.check_output([args.nvcc, "--version"], text=True)
    report = {"compiler": version, "device": os.environ.get("CUDA_VISIBLE_DEVICES"), "lessons": records}
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(any(record["compile"] != "pass" or any(run["status"] != "pass" for run in record["runs"])
                   for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
