"""Check the exact pinned original and reformatted files present on the build host."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    inventory = json.loads((ROOT / "source_inventory.json").read_text())["repositories"]
    matches = 0
    errors = []
    for repository in inventory:
        for entry in repository["files"]:
            for side, key in (("baseline", "source_sha256"), ("styled", "styled_sha256")):
                path = ROOT / repository["repo"] / side / entry["path"]
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry[key]:
                    errors.append(str(path))
                else:
                    matches += 1
    report = {"matched": matches, "errors": errors}
    (ROOT / "source_hash_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if errors:
        raise SystemExit("Some staged source files do not match their pinned hashes.")


if __name__ == "__main__":
    main()
