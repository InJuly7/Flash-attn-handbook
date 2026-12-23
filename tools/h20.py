"""Run the forward correctness lessons in the user's H20 container."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="h20")
    parser.add_argument("--container", default="song-ncu")
    parser.add_argument("--id", action="append")
    parser.add_argument("--target", choices=["sm_80", "sm_90", "sm_90a"], default="sm_80")
    parser.add_argument("--cutlass-path", type=Path, default=Path(os.environ.get(
        "CUTLASS_PATH", ROOT.parent / "cutlass-handbook/third-party/cutlass")))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "codex-output/verification" / f"h20-{args.target}").resolve()
    output.mkdir(parents=True, exist_ok=True)

    def remote(command, **kwargs):
        return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.host,
                               shlex.join(["docker", "exec", "-i", args.container, *command])], **kwargs)

    # Use an idle device in the existing one-GPU container.
    gpu = remote(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                 capture_output=True, text=True, check=True).stdout.strip()
    print(gpu, flush=True)
    free = [row.split(",") for row in gpu.splitlines() if len(row.split(",")) == 4]
    if not any("H20" in row[1] and int(row[2]) < 100 and int(row[3]) == 0 for row in free):
        raise SystemExit("H20 is busy; retry when an idle device is available.")
    (output / "gpu.txt").write_text(gpu + "\n")

    manifest = json.loads((ROOT / "curriculum.json").read_text())
    lessons = [lesson for lesson in manifest["lessons"] if lesson["target"] == args.target]
    if args.id:
        lessons = [lesson for lesson in lessons if lesson["id"] in args.id]
        if {lesson["id"] for lesson in lessons} != set(args.id):
            raise SystemExit("Some selected IDs do not match the requested target.")
    if not lessons:
        raise SystemExit("No lessons for selected target.")
    paths = [ROOT / lesson["path"] for lesson in lessons] + [ROOT / "curriculum.json", ROOT / "tools/run.py"]
    paths.extend(ROOT / dependency for lesson in lessons for dependency in lesson.get("dependencies", []))
    paths = list(dict.fromkeys(paths))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
        if any(lesson.get("cutlass") for lesson in lessons):
            include = args.cutlass_path / "include"
            if not (include / "cute/tensor.hpp").is_file():
                parser.error("provide CUTLASS headers with --cutlass-path")
            archive.add(include, arcname="third-party/cutlass/include")
    directory = remote(["mktemp", "-d", "/tmp/flash-attn-handbook.XXXXXXXX"], capture_output=True,
                       text=True, check=True).stdout.strip()
    if not re.fullmatch(r"/tmp/flash-attn-handbook\.[A-Za-z0-9]+", directory):
        raise ValueError(f"unexpected temporary directory: {directory}")
    try:
        remote(["tar", "-xzf", "-", "-C", directory], input=buffer.getvalue(), check=True)
        target = "sm_90" if args.target == "sm_80" else args.target
        device = next(row[0].strip() for row in free if "H20" in row[1] and int(row[2]) < 100 and int(row[3]) == 0)
        command = ["env", f"CUDA_VISIBLE_DEVICES={device}", "python3", f"{directory}/tools/run.py",
                   "--run", "--arch", target, "--cutlass-path", f"{directory}/third-party/cutlass",
                   "--output-dir", f"{directory}/logs"]
        for lesson in lessons:
            command += ["--id", lesson["id"]]
        result = remote(command)
        logs = remote(["tar", "-cf", "-", "-C", f"{directory}/logs", "--exclude=demo", "."],
                      capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(logs.stdout), mode="r") as archive:
            for member in archive.getmembers():
                path = Path(member.name)
                if member.isfile() and not path.is_absolute() and ".." not in path.parts:
                    target_file = output / path
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    target_file.write_bytes(archive.extractfile(member).read())
        return result.returncode
    finally:
        remote(["rm", "-rf", "--", directory], check=True)


if __name__ == "__main__":
    raise SystemExit(main())
