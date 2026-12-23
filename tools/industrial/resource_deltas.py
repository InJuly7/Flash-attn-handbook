"""Collect exact per-function resource changes from the completed SASS audits."""

import json
from pathlib import Path
import re

from audit_matrix import resources

ROOT = Path(__file__).resolve().parent


def main():
    changes = []
    for name, native in (("sass_results.jsonl", False), ("native_results.jsonl", True)):
        log = ROOT / name
        if not log.exists():
            continue
        records = {
            (r["repo"], r.get("object")): r
            for r in (json.loads(line) for line in log.read_text().splitlines())
        }
        for (repo, rel), record in records.items():
            if (
                not rel
                or record.get("error")
                or record.get("functions_original") == record.get("identical_resources")
            ):
                continue
            folder = "native" if native else "build_release" if rel.startswith("fa3") else "build"
            base = ROOT / repo / folder
            before, after = (resources(base / side / rel) for side in ("baseline", "styled"))
            for function in sorted(before.keys() & after.keys()):
                if before[function] == after[function]:
                    continue
                old = int(re.search(r"REG:(\d+)", before[function]).group(1))
                new = int(re.search(r"REG:(\d+)", after[function]).group(1))
                changes.append(
                    {
                        "repo": repo,
                        "object": rel,
                        "profile": "native" if native else "H20",
                        "function": function,
                        "registers_original": old,
                        "registers_styled": new,
                        "register_delta": new - old,
                        "resources_original": before[function],
                        "resources_styled": after[function],
                    }
                )
    (ROOT / "resource_deltas.json").write_text(json.dumps(changes, indent=2) + "\n")
    print("resource changes", len(changes))


if __name__ == "__main__":
    main()
