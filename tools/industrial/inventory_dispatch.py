"""Extract every explicit CUDA forward instantiation and aggregate include from pinned sources."""

from pathlib import Path
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "codex-output/upstream"
OUT = ROOT / "surveys/industrial"
registry = json.loads((OUT / "source_inventory.json").read_text())
records = []
for repo in registry["repositories"]:
    source = BASE / repo["upstream"]
    for f in repo["files"]:
        if f["role"] != "instantiation":
            continue
        rel = f["path"]
        orig = subprocess.check_output(
            ["git", "-C", str(source), "show", f"{repo['commit']}:{rel}"], text=True
        )
        styled = (ROOT / "cutlass-cute/industrial" / repo["repo"] / rel).read_text()

        # Explicit specializations and explicit instantiations both use this pattern.
        # Extern declarations are dependencies, not new template instantiations.
        def templates(text):
            rx = r"(?:^|\n)\s*(?:extern\s+)?template(?:\s*<>\s*\n\s*)?\s*void\s+(run_mha_fwd_\w*)\s*<([^>]+)>"
            return sorted({(m[0], re.sub(r"\s+", "", m[1])) for m in re.findall(rx, text)})

        before = templates(orig)
        after = templates(styled)
        if before != after:
            raise ValueError(f"{repo['repo']} {rel} changed explicit dispatch {before} vs {after}")
        includes = re.findall(r'^\s*#include\s*"([^"]+\.cu)"', orig, re.M)
        if not before and not includes:
            raise ValueError(f"unclassified forward instantiation {rel}")
        arch = "sm100" if rel.endswith("_sm100.cu") else "sm90" if rel.endswith("_sm90.cu") else "sm80"
        role = "fa2" if rel.startswith("csrc/") else "fa3"
        records.append(
            {
                "repo": repo["repo"],
                "version": role,
                "file": rel,
                "arch": arch,
                "templates": [{"function": x[0], "arguments": x[1]} for x in before],
                "aggregate_includes": includes,
            }
        )
(OUT / "dispatch_inventory.json").write_text(
    json.dumps({"explicit_files": len(records), "entries": records}, indent=2) + "\n"
)
from collections import Counter

print("classified", len(records), Counter((x["repo"], x["version"], x["arch"]) for x in records))
