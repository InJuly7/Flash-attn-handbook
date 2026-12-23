"""Compare machine instructions and resource usage for completed original/styled objects."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
from build_matrix import symbols_sass

ROOT = Path(__file__).resolve().parent


def resources(path):
    result = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(path)], check=True, capture_output=True, text=True
    )
    out = {}
    for function, values in re.findall(r"Function ([^:\n]+):\s*\n\s*([^\n]+)", result.stdout):
        out[function] = values.strip()
    return out


def compare(job):
    repo, rel, before, after = job
    try:
        a, b = symbols_sass(before), symbols_sass(after)
        ar, br = resources(before), resources(after)
        shared = a.keys() & b.keys()
        same = {k: a[k] == b[k] for k in shared}
        return {
            "repo": repo,
            "object": str(rel),
            "functions_original": len(a),
            "functions_styled": len(b),
            "identical_sass": sum(same.values()),
            "identical_resources": sum(ar.get(k) == br.get(k) and k in ar for k in shared),
            "same_symbols": a.keys() == b.keys(),
            "changed_symbols": sorted(k for k, v in same.items() if not v),
            "missing_symbols": sorted(a.keys() - b.keys()),
            "new_symbols": sorted(b.keys() - a.keys()),
        }
    except Exception as e:
        return {"repo": repo, "object": str(rel), "error": repr(e)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--repo", choices=("vllm", "sglang"))
    parser.add_argument("--match", default="")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    path = ROOT / "sass_results.jsonl"
    done = (
        {
            (x["repo"], x["object"])
            for x in (json.loads(l) for l in path.read_text().splitlines())
            if not x.get("error")
        }
        if path.exists()
        else set()
    )
    tasks = []
    for repo in ("vllm", "sglang"):
        if args.repo and repo != args.repo:
            continue
        for folder, versions in (
            ("build", ("fa2", "fa2-selected-mha")),
            ("build_release", ("fa3", "fa3-vcolmajor", "fa3-vllm-package")),
        ):
            root = ROOT / repo / folder
            original = root / "baseline"
            styled = root / "styled"
            for before in original.rglob("*.o"):
                rel = before.relative_to(original)
                after = styled / rel
                if rel.parts[0] not in versions:
                    continue
                if args.match not in str(rel):
                    continue
                if (args.retry or (repo, str(rel)) not in done) and after.is_file():
                    tasks.append((repo, rel, before, after))
    print("SASS comparisons pending:", len(tasks), flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for record in pool.map(compare, tasks):
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(
                record["repo"],
                record["object"],
                record.get("identical_sass"),
                record.get("functions_original"),
                flush=True,
            )


if __name__ == "__main__":
    main()
