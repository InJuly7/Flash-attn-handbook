"""Compile/link actual upstream translation units for each registered forward dispatch."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import threading
from vcolmajor_compat import ensure_overlay

ROOT = Path(__file__).resolve().parent
TORCH = Path("/opt/conda/lib/python3.11/site-packages/torch")
DTYPE = {"fp16": 0, "bf16": 1, "e4m3": 2}
COMMON = [
    "nvcc",
    "-O3",
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "-Xcompiler=-fPIC",
    "-DFLASHATTENTION_DISABLE_BACKWARD",
    "-DFLASHATTENTION_DISABLE_DROPOUT",
    "-Xptxas=-v",
]
lock = threading.Lock()
object_locks = {}


def build_root(repo, version):
    return ROOT / repo / ("build_release" if version == 3 else "build")


def compiler_parallelism(repo, version, path):
    # Non-causal SGL FA2 Split-KV instantiates both global and local masks
    # and emits hundreds of MB of PTX. Parallelize compiler optimizations
    # for this large TU, preserving all original template instantiations.
    filename = Path(path).name
    if (
        repo == "sglang"
        and version == 2
        and filename.startswith("flash_fwd_split_hdim")
        and "causal" not in filename
    ):
        return ["--split-compile=8", "-Xptxas=--split-compile=8"]
    return []


def compile_flags(repo, version, variant, v_colmajor=False, package_profile=False, selected_mha=False):
    home = ROOT / repo
    source = ensure_overlay(repo, variant) if v_colmajor else home / variant
    flags = COMMON + [
        "-arch=" + ("sm_90" if version == 2 else "sm_90a"),
        "-I" + str(home / "cutlass/include"),
        "-I" + str(ROOT / "compat"),
        "-I" + str(TORCH / "include"),
        "-I" + str(TORCH / "include/torch/csrc/api/include"),
        "-I" + str(source / ("csrc/flash_attn/src" if version == 2 else "hopper")),
    ]
    if repo == "vllm" or version == 2:
        flags.append("-DCUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL=1")
    if repo == "vllm" and version == 2:
        # vLLM's sparse launch calls the newer stable CUDA-check names
        # directly. On Torch 2.8 the corresponding c10 host macros exist.
        flags += [
            "-DSTD_CUDA_CHECK=C10_CUDA_CHECK",
            "-DSTD_CUDA_KERNEL_LAUNCH_CHECK=C10_CUDA_KERNEL_LAUNCH_CHECK",
        ]
    if selected_mha:
        # Use the upstream feature switches for the exact requested ordinary
        # aligned MHA case when the full source configuration miscompiles.
        flags += [
            "-DFLASHATTENTION_DISABLE_LOCAL",
            "-DFLASHATTENTION_DISABLE_ALIBI",
            "-DFLASHATTENTION_DISABLE_SOFTCAP",
            "-DFLASHATTENTION_DISABLE_UNEVEN_K",
        ]
    if version == 3:
        # FA3's release build disables CuTe device asserts. FP8 WGMMA
        # transpose kernels can fail with the upstream debug paths enabled.
        flags += [
            "-DNDEBUG",
            "-lineinfo",
            "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
            "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
            "-DCUTLASS_ENABLE_GDC_FOR_SM90",
        ]
        if v_colmajor:
            flags += ["-DFLASHATTENTION_ENABLE_VCOLMAJOR", "-DFLASHATTENTION_DISABLE_APPENDKV"]
        if package_profile:
            flags += [
                "-DFLASHATTENTION_DISABLE_UNEVEN_K",
                "-DFLASHATTENTION_DISABLE_PYBIND",
                "-DFLASHATTENTION_VARLEN_ONLY",
                "-DFLASHATTENTION_PACKGQA_ONLY",
                "-DFLASHATTENTION_DISABLE_CLUSTER",
                "-DFLASHATTENTION_DISABLE_SM8x",
                "-DFLASHATTENTION_DISABLE_APPENDKV",
                "-DUSE_CUDA",
            ]
    return flags


def compile_object(repo, version, side, path, v_colmajor=False, package_profile=False, selected_mha=False):
    home = ROOT / repo
    source = ensure_overlay(repo, side) if v_colmajor else home / side
    src = source / path
    profile = (
        f"fa{version}"
        + ("-vcolmajor" if v_colmajor else "")
        + ("-vllm-package" if package_profile else "")
        + ("-selected-mha" if selected_mha else "")
    )
    obj = build_root(repo, version) / side / profile / path.replace("/", "_").replace(".cu", ".o")
    obj.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        item_lock = object_locks.setdefault(obj, threading.Lock())
    with item_lock, obj.with_suffix(".lock").open("w") as file_lock:
        fcntl.flock(file_lock, fcntl.LOCK_EX)
        if obj.exists():
            return obj
        temp = obj.with_suffix(".tmp.o")
        cmd = (
            compile_flags(repo, version, side, v_colmajor, package_profile, selected_mha)
            + ([] if selected_mha else compiler_parallelism(repo, version, path))
            + [
                "-c",
                str(src),
                "-o",
                str(temp),
            ]
        )
        start = time.monotonic()
        with obj.with_suffix(".log").open("w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f"compile failed: {obj.with_suffix('.log')}")
        temp.replace(obj)
        print(
            repo, side, f"fa{version}", Path(path).name, round(time.monotonic() - start, 1), "s", flush=True
        )
        return obj


def symbols_sass(path):
    """Hash the SASS instruction encodings per mangled function, independent of path."""
    proc = subprocess.Popen(
        ["cuobjdump", "--dump-sass", str(path)], stdout=subprocess.PIPE, text=True, stderr=subprocess.DEVNULL
    )
    functions = {}
    current = None
    digest = None
    for line in proc.stdout:
        if "Function :" in line:
            if current and digest:
                functions[current] = digest.hexdigest()
            current = line.split("Function :", 1)[1].strip()
            digest = hashlib.sha256()
        elif current and "/*" in line and "*/" in line:
            digest.update(line.strip().encode())
    if current and digest:
        functions[current] = digest.hexdigest()
    if proc.wait():
        raise RuntimeError(f"cuobjdump failed: {path}")
    return functions


def build_route(route, side):
    repo = route["repo"]
    key = route["key"]
    spec = route["spec"]
    version = spec["version"]
    v_colmajor = spec.get("v_colmajor", False)
    package_profile = spec.get("package_profile", False)
    selected_mha = spec.get("selected_mha", False)
    out = build_root(repo, version) / side / "libs"
    out.mkdir(parents=True, exist_ok=True)
    library = out / (key + ".so")
    with library.with_suffix(".lock").open("w") as library_lock:
        fcntl.flock(library_lock, fcntl.LOCK_EX)
        if library.exists():
            return {"repo": repo, "key": key, "side": side, "status": "pass", "library": str(library)}
        objects = [
            compile_object(repo, version, side, p, v_colmajor, package_profile, selected_mha)
            for p in spec["files"]
        ]
        dtype = next(x for x in DTYPE if f"_{x}_" in spec["source"])
        macros = {
            "FA_VERSION": version,
            "TEST_DTYPE": DTYPE[dtype],
            "TEST_DIM": spec["dim"],
            "TEST_DIM_V": spec["dim_v"],
            "TEST_CAUSAL": int(spec["causal"]),
            "TEST_SPLIT": int(spec["split"]),
            "TEST_PAGED": int(spec["paged"]),
            "TEST_SOFTCAP": int(spec["softcap"]),
            "TEST_PACK": int(spec["pack"]),
            "TEST_SPARSE": int(spec.get("sparse", False)),
            "TEST_APPEND": int(key.endswith("-append")),
        }
        defs = [f"-D{k}={v}" for k, v in macros.items()]
        if repo == "vllm":
            defs.append("-DTEST_VLLM")
        temp_library = library.with_suffix(".tmp.so")
        cmd = (
            compile_flags(repo, version, side, v_colmajor, package_profile, selected_mha)
            + defs
            + [
                str(ROOT / "adapter.cu"),
                *map(str, objects),
                "-shared",
                "-Xlinker=-Bsymbolic",
                "-L" + str(TORCH / "lib"),
                "-lc10",
                "-lc10_cuda",
                "-ltorch_cpu",
                "-ltorch_cuda",
                "-o",
                str(temp_library),
            ]
        )
        with library.with_suffix(".log").open("w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            temp_library.unlink(missing_ok=True)
            raise RuntimeError(f"link failed: {library.with_suffix('.log')}")
        temp_library.replace(library)
        print("ready", repo, side, key, flush=True)
        return {"repo": repo, "key": key, "side": side, "status": "pass", "library": str(library)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--exclude-plan", type=Path, help="skip route keys already queued in another build")
    parser.add_argument("--priority-fa3", action="store_true", help="interleave FA3 before FA2")
    parser.add_argument("--reverse-order", action="store_true", help="build feature-heavy routes first")
    parser.add_argument("--limit", type=int, default=0, help="limit number of distinct routes for a probe")
    parser.add_argument("--repo", choices=["vllm", "sglang"])
    parser.add_argument("--version", type=int, choices=[2, 3])
    parser.add_argument("--match", default="")
    parser.add_argument("--exclude-match", action="append", default=[])
    parser.add_argument(
        "--existing-only", action="store_true", help="reconcile already linked libraries without compiling"
    )
    parser.add_argument("--plan", type=Path, default=ROOT / "dispatch_cases.json")
    args = parser.parse_args()
    routes = json.loads(args.plan.read_text())["routes"]
    exclude = set()
    if args.exclude_plan:
        exclude = {(x["repo"], x["key"]) for x in json.loads(args.exclude_plan.read_text())["routes"]}
    unique = {}
    for route in routes:
        if (route["repo"], route["key"]) in exclude:
            continue
        if args.repo and route["repo"] != args.repo:
            continue
        if args.version and route["spec"]["version"] != args.version:
            continue
        if args.match not in route["key"]:
            continue
        if any(token in route["key"] for token in args.exclude_match):
            continue
        unique.setdefault((route["repo"], route["key"]), route)
    # First build sources that allow baseline A/B of common dense FP16/BF16
    # across all head dimensions, then additional split/softcap/paging routes.
    ordered = sorted(
        unique.values(),
        key=lambda r: (
            r["spec"]["split"],
            r["spec"]["softcap"],
            r["spec"]["paged"],
            (-r["spec"]["version"] if args.priority_fa3 else r["spec"]["version"]),
            r["spec"]["dim"],
            r["repo"],
            r["key"],
        ),
    )
    if args.reverse_order:
        ordered.reverse()
    if args.limit:
        ordered = ordered[: args.limit]
    if not ordered:
        raise SystemExit("no routes")
    # Build pairs in alternating order so that every completed pair can be benchmarked independently.
    tasks = [(r, side) for r in ordered for side in ("baseline", "styled")]
    if args.existing_only:
        tasks = [
            (r, side)
            for r, side in tasks
            if (build_root(r["repo"], r["spec"]["version"]) / side / "libs" / (r["key"] + ".so")).is_file()
        ]
    status = ROOT / "build_status.jsonl"
    print("build tasks", len(tasks), flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(build_route, r, side): (r, side) for r, side in tasks}
        for f in as_completed(futures):
            r, side = futures[f]
            try:
                record = f.result()
            except Exception as e:
                record = {"repo": r["repo"], "key": r["key"], "side": side, "status": "fail", "error": str(e)}
                print(record, flush=True)
            with status.open("a") as out:
                out.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
