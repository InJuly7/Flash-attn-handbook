"""Reproduce the exact styled source snapshot in scratch space and verify its hashes."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from import_sources import ROOT, UPSTREAM, convert
from normalize_layouts import normalize_tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundled = (
        ROOT.parent / "cuda-handbook/codex-output/tooling/clang-format-19/clang_format/data/bin/clang-format"
    )
    formatter = shutil.which("clang-format-19") or (str(bundled) if bundled.is_file() else "clang-format")
    parser.add_argument("--clang-format", default=formatter)
    args = parser.parse_args()
    version = subprocess.check_output([args.clang_format, "--version"], text=True).strip()
    if "version 19.1.7" not in version:
        raise SystemExit(f"Exact reproduction uses clang-format 19.1.7; found {version}")
    inventory = json.loads((ROOT / "surveys/industrial/source_inventory.json").read_text())["repositories"]
    scratch = ROOT / "codex-output/industrial"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="style-reproduction-", dir=scratch) as work:
        destination = Path(work)
        paths = []
        for record in inventory:
            source = UPSTREAM / record["upstream"]
            commit = record["commit"]
            for entry in record["files"]:
                relative = Path(entry["path"])
                original = subprocess.check_output(["git", "-C", str(source), "show", f"{commit}:{relative}"])
                assert hashlib.sha256(original).hexdigest() == entry["source_sha256"], relative
                path = destination / record["repo"] / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(convert(original.decode(), relative)[0])
                paths.append((path, entry["styled_sha256"]))
        normalize_tree(destination)
        subprocess.run(
            [args.clang_format, "-i", f"--style=file:{ROOT / '.clang-format'}", *[str(p) for p, _ in paths]],
            check=True,
        )
        changed = [
            str(p.relative_to(destination))
            for p, digest in paths
            if hashlib.sha256(p.read_bytes()).hexdigest() != digest
        ]
        if changed:
            raise SystemExit(f"Reproduction mismatch ({len(changed)} files): {changed[:20]}")
    print(f"{len(paths)} source files reproduced exactly ({version})")


if __name__ == "__main__":
    main()
