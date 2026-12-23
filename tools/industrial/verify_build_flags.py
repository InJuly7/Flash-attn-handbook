"""Check that each compiled A/B object and library used the same compiler options."""

from collections import Counter
import json
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parent


def options(log):
    # Ignore source, output and include/library directory paths, which differ
    # between pinned original and styled checkouts. Compare all compiler flags.
    return Counter(
        token
        for token in shlex.split(log.open().readline())
        if token.startswith("-") and not token.startswith(("-I", "-L"))
    )


def main():
    routes = json.loads((ROOT / "dispatch_cases.json").read_text())["routes"]
    pairs = set()
    for route in routes:
        repo, key, spec = route["repo"], route["key"], route["spec"]
        version = spec["version"]
        folder = "build_release" if version == 3 else "build"
        profile = f"fa{version}"
        if spec.get("v_colmajor"):
            profile += "-vcolmajor"
        if spec.get("package_profile"):
            profile += "-vllm-package"
        if spec.get("selected_mha"):
            profile += "-selected-mha"
        for name in spec["files"]:
            pairs.add((repo, folder, profile + "/" + name.replace("/", "_").removesuffix(".cu") + ".log"))
        pairs.add((repo, folder, "libs/" + key + ".log"))
    native_log = ROOT / "native_results.jsonl"
    if native_log.exists():
        native_records = {
            (r["repo"], r["source"], r["target"]): r
            for r in (json.loads(x) for x in native_log.read_text().splitlines())
        }
        for record in native_records.values():
            if not record.get("error"):
                pairs.add((record["repo"], "native", record["object"].removesuffix(".o") + ".log"))
    records = {}
    for repo, folder, name in sorted(pairs):
        report = records.setdefault(folder, {"pairs": 0, "matched": 0, "missing": [], "differences": []})
        report["pairs"] += 1
        before, after = (ROOT / repo / folder / side / name for side in ("baseline", "styled"))
        if not before.is_file() or not after.is_file():
            report["missing"].append({"repo": repo, "file": name})
            continue
        a, b = options(before), options(after)
        if a == b:
            report["matched"] += 1
        else:
            report["differences"].append(
                {
                    "repo": repo,
                    "file": name,
                    "baseline_only": list((a - b).elements()),
                    "styled_only": list((b - a).elements()),
                }
            )
    (ROOT / "compiler_flags_check.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
