"""Stage pinned original/styled CUDA sources, build on H20 and collect A/B results."""

import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/industrial"
SURVEY = ROOT / "surveys/industrial"
OUTPUT = ROOT / "codex-output/industrial"
STATE = OUTPUT / "remote.json"


def remote(state, command, **kwargs):
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            state["host"],
            shlex.join(["docker", "exec", "-i", state["container"], *command]),
        ],
        check=True,
        **kwargs,
    )


def save(state):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2) + "\n")


def git_archive(repo, commit, prefix, paths):
    return subprocess.check_output(
        ["git", "-C", str(repo), "archive", "--format=tar.gz", f"--prefix={prefix}/", commit, *paths]
    )


def stage(args):
    if STATE.exists():
        raise SystemExit(f"Saved remote workspace already exists: {STATE}; use status/start/collect.")
    state = {"host": args.host, "container": args.container}
    state["directory"] = remote(
        state, ["mktemp", "-d", "/tmp/fa-industrial.XXXXXXXX"], capture_output=True, text=True
    ).stdout.strip()
    state["phase"] = "staging"
    save(state)
    base = state["directory"]
    inventory = json.loads((SURVEY / "source_inventory.json").read_text())["repositories"]
    for record in inventory:
        name, pin = record["repo"], record["commit"]
        original = ROOT / "codex-output/upstream" / record["upstream"]
        paths = ["csrc/flash_attn", "hopper"]
        if any(f["path"].startswith("csrc/common/") for f in record["files"]):
            paths.append("csrc/common")
        raw = git_archive(original, pin, f"{name}/baseline", paths)
        remote(state, ["tar", "-xzf", "-", "-C", base], input=raw)
        raw = git_archive(
            args.cutlass_path, record["cutlass_commit"], f"{name}/cutlass", ["include", "tools/util/include"]
        )
        remote(state, ["tar", "-xzf", "-", "-C", base], input=raw)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for record in inventory:
            name = record["repo"]
            archive.add(ROOT / "cutlass-cute/industrial" / name, arcname=f"{name}/styled")
        archive.add(TOOLS / "compat", arcname="compat")
        for script in (
            "adapter.cu",
            "build_matrix.py",
            "benchmark.py",
            "audit_matrix.py",
            "follow_build.py",
            "native_audit.py",
            "vcolmajor_compat.py",
            "verify_remote_source.py",
            "ncu_trace.py",
            "resource_deltas.py",
            "verify_build_flags.py",
        ):
            archive.add(TOOLS / script, arcname=script)
        for manifest in (
            "shape_cases.json",
            "dispatch_cases.json",
            "dispatch_inventory.json",
            "source_inventory.json",
        ):
            archive.add(SURVEY / manifest, arcname=manifest)
    remote(state, ["tar", "-xzf", "-", "-C", base], input=buf.getvalue())
    remote(state, ["python3", f"{base}/verify_remote_source.py"])
    state["phase"] = "ready"
    save(state)
    print(base)


def launch(state, script, args, log):
    base = state["directory"]
    command = shlex.join(["python3", f"{base}/{script}", *map(str, args)])
    logfile = shlex.quote(f"{base}/{log}")
    shell = f"nohup {command} > {logfile} 2>&1 < /dev/null & echo $!"
    return int(remote(state, ["sh", "-c", shell], capture_output=True, text=True).stdout.strip())


def start(state, args):
    gpu = remote(
        state,
        ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(gpu)
    if not any(
        "H20" in name and int(memory) < 100 and int(util) == 0
        for name, memory, util in (x.split(",") for x in gpu.splitlines())
    ):
        raise SystemExit("An idle H20 is required for A/B timing.")
    pids = [v for k, v in state.items() if k.endswith("_pid")]
    if pids:
        result = remote(
            state,
            ["sh", "-c", f"ps -o stat= -p {','.join(map(str, pids))} || true"],
            capture_output=True,
            text=True,
        )
        if any(not x.strip().startswith("Z") for x in result.stdout.splitlines() if x.strip()):
            raise SystemExit("Existing build/follower is running. Use status or collect.")
    for field in list(state):
        if field.endswith("_pid"):
            del state[field]
    state["build_pid"] = launch(
        state, "build_matrix.py", ["--jobs", args.jobs, "--priority-fa3"], "build_matrix.log"
    )
    state["follow_pid"] = launch(state, "follow_build.py", [state["build_pid"]], "follow_build.log")
    if args.native_jobs:
        state["native_pid"] = launch(
            state, "native_audit.py", ["--jobs", args.native_jobs, "--arch", "sm80"], "native_audit.log"
        )
        state["sm100_pid"] = launch(
            state, "native_audit.py", ["--jobs", 2, "--arch", "sm100"], "native_sm100.log"
        )
    save(state)
    print(state)


def collect(state):
    base = state["directory"]
    for name in ("source_hash_check.json", "resource_deltas.json", "compiler_flags_check.json"):
        check = remote(
            state,
            ["sh", "-c", 'if [ -f "$1" ]; then cat "$1"; fi', "sh", f"{base}/{name}"],
            capture_output=True,
        )
        if check.stdout:
            report = json.loads(check.stdout)
            (ROOT / "results/industrial").mkdir(parents=True, exist_ok=True)
            (ROOT / "results/industrial" / name).write_text(json.dumps(report, indent=2) + "\n")
    for name in (
        "build_status.jsonl",
        "benchmark_results.jsonl",
        "sass_results.jsonl",
        "native_results.jsonl",
    ):
        result = remote(
            state,
            ["sh", "-c", 'if [ -f "$1" ]; then cat "$1"; fi', "sh", f"{base}/{name}"],
            capture_output=True,
        )
        # A worker may be writing the final line during collection. Preserve
        # only complete records and never silently turn an invalid row into data.
        data = result.stdout
        if data and not data.endswith(b"\n"):
            data = data[: data.rfind(b"\n") + 1]
        if data:
            for line in data.splitlines():
                json.loads(line)
            (OUTPUT / name).write_bytes(data)
            print(name, len(data.splitlines()))
    subprocess.run(["python3", str(TOOLS / "report.py")], check=True)


def status(state):
    base = state["directory"]
    pids = [v for k, v in state.items() if k.endswith("_pid")]
    if pids:
        remote(state, ["sh", "-c", f"ps -p {','.join(map(str, pids))} -o pid,etime,stat,args || true"])
    remote(
        state,
        [
            "sh",
            "-c",
            'for f in "$1"/*status.jsonl "$1"/*results.jsonl; do [ ! -f "$f" ] || wc -l "$f"; done',
            "sh",
            base,
        ],
    )


def handwritten(state, args):
    gpu = remote(state, ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu",
                         "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    print(gpu, flush=True)
    if not any("H20" in name and int(memory) < 100 and int(util) == 0
               for name, memory, util in (row.split(",") for row in gpu.splitlines())):
        raise SystemExit("An idle H20 is required for A/B timing.")
    base = state["directory"]
    directory = remote(state, ["mktemp", "-d", f"{base}/handwritten.XXXXXXXX"],
                       capture_output=True, text=True).stdout.strip()
    output = args.output_dir or ROOT / "codex-output/handwritten/reproduction"
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "flash-attn-v3/fa3_tma_wgmma_attention.cu"
    benchmark = TOOLS / "benchmark_handwritten.py"
    for file in (source, benchmark):
        remote(state, ["tee", f"{directory}/{file.name}"], input=file.read_bytes(), stdout=subprocess.DEVNULL)
    remote_source = f"{directory}/{source.name}"
    library = f"{directory}/fa3_cuda.so"
    command = ["nvcc", "-DFA3_LIBRARY", "-std=c++17", "-O3", "-arch=sm_90a", "-Xptxas=-v",
               "-Xcompiler=-fPIC", "--shared", remote_source, "-lcuda", "-o", library]
    try:
        compiled = remote(state, command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as error:
        (output / "compile.log").write_bytes(error.stdout)
        raise
    (output / "compile.log").write_bytes(compiled.stdout)
    remote(state, ["env", f"PYTHONPATH={base}", "python3", f"{directory}/{benchmark.name}", "--matrix-root", base,
                   "--library", library, "--source", remote_source,
                   "--output", f"{directory}/results.json", "--reps", str(args.reps), "--trace"])
    for name, command in (
        ("results.json", ["cat", f"{directory}/results.json"]),
        ("resource-usage.txt", ["cuobjdump", "--dump-resource-usage", library]),
        ("fa3.sass", ["cuobjdump", "--dump-sass", library]),
    ):
        result = remote(state, command, capture_output=True)
        (output / name).write_bytes(result.stdout)
    print(output)


def strategies(state, args):
    gpu = remote(state, ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu",
                         "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    print(gpu, flush=True)
    if not any("H20" in name and int(memory) < 100 and int(util) == 0
               for name, memory, util in (row.split(",") for row in gpu.splitlines())):
        raise SystemExit("An idle H20 is required for A/B timing.")
    base = state["directory"]
    directory = remote(state, ["mktemp", "-d", f"{base}/strategies.XXXXXXXX"],
                       capture_output=True, text=True).stdout.strip()
    output = args.output_dir or ROOT / "codex-output/strategies/reproduction"
    output.mkdir(parents=True, exist_ok=True)
    lesson_dir = ROOT / "flash-attn-v3"
    experiments = [
        ("intra", "fa3_intra_overlap_attention.cu", "benchmark_intra.py"),
        ("ws", "fa3_ws_attention.cu", "benchmark_ws.py"),
        ("cluster", "fa3_cluster_attention.cu", "benchmark_cluster.py"),
    ]
    files = [lesson_dir / name for _, name, _ in experiments]
    files += [lesson_dir / name for name in ("fa3_hopper_primitives.cuh", "fa3_ws_math.cuh", "fa3_strategy_test_support.cuh")]
    files += [TOOLS / "benchmark_handwritten.py", *(TOOLS / script for _, _, script in experiments)]
    for file in files:
        remote(state, ["tee", f"{directory}/{file.name}"], input=file.read_bytes(), stdout=subprocess.DEVNULL)
    for name, source, script in experiments:
        source_path = f"{directory}/{source}"
        library = f"{directory}/{name}.so"
        compile_command = ["nvcc", "-DFA3_LIBRARY", "-std=c++17", "-O3", "-arch=sm_90a", "-Xptxas=-v",
                           "-Xcompiler=-fPIC", "--shared", source_path, "-lcuda", "-o", library]
        try:
            compiled = remote(state, compile_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as error:
            (output / f"{name}-compile.log").write_bytes(error.stdout)
            raise
        (output / f"{name}-compile.log").write_bytes(compiled.stdout)
        result_path = f"{directory}/{name}.json"
        remote(state, ["env", f"PYTHONPATH={base}", "python3", f"{directory}/{script}",
                       "--matrix-root", base, "--library", library, "--source", source_path,
                       "--output", result_path, "--reps", str(args.reps), "--trace"])
        for suffix, command in (
            (".json", ["cat", result_path]),
            ("-resources.txt", ["cuobjdump", "--dump-resource-usage", library]),
            (".sass", ["cuobjdump", "--dump-sass", library]),
        ):
            result = remote(state, command, capture_output=True)
            (output / f"{name}{suffix}").write_bytes(result.stdout)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "start", "status", "collect", "handwritten", "strategies"))
    parser.add_argument("--host", default="h20")
    parser.add_argument("--container", default="song-ncu")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--native-jobs", type=int, default=0)
    parser.add_argument("--reps", type=int, default=40)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--cutlass-path", type=Path, default=ROOT.parent / "cutlass-handbook/third-party/cutlass"
    )
    args = parser.parse_args()
    if args.command == "stage":
        stage(args)
        return
    state = json.loads(STATE.read_text())
    if args.command == "start":
        start(state, args)
    elif args.command == "status":
        status(state)
    elif args.command == "handwritten":
        handwritten(state, args)
    elif args.command == "strategies":
        strategies(state, args)
    else:
        collect(state)


if __name__ == "__main__":
    main()
