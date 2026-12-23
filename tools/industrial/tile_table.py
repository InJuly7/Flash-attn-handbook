"""Prove source-level tile selection equivalence for FA3 full dispatch input domain."""

from pathlib import Path
import csv
import subprocess
import json

ROOT = Path(__file__).resolve().parents[2]
out = ROOT / "codex-output/industrial/tile-tables"
out.mkdir(parents=True, exist_ok=True)
cases = {}
for repo, upstream in [("vllm", "vllm-flash-attention"), ("sglang", "sgl-flash-attn")]:
    outputs = {}
    for side, root in [
        ("baseline", ROOT / "codex-output/upstream" / upstream),
        ("styled", ROOT / "cutlass-cute/industrial" / repo),
    ]:
        exe = out / f"{repo}-{side}"
        cmd = [
            "g++",
            "-std=c++17",
            "-O2",
            "-I",
            str(root / "hopper"),
            str(ROOT / "tools/industrial/tile_table.cpp"),
            "-o",
            str(exe),
        ]
        if repo == "vllm":
            cmd.append("-DTEST_VLLM")
        subprocess.run(cmd, check=True)
        raw = subprocess.check_output([str(exe)])
        outputs[side] = raw
        (out / f"{repo}-{side}.csv").write_bytes(raw)
    assert outputs["baseline"] == outputs["styled"], f"{repo} changed tile selection"
    lines = outputs["baseline"].decode().splitlines()
    cases[repo] = {
        "all_choices": len(lines),
        "sm90": sum(x.startswith("sm90,") for x in lines),
        "sm8x": sum(x.startswith("sm8x,") for x in lines),
        "equal": True,
    }
    # The table is durable and useful as a source-derived catalog, even if not
    # every theoretical template combination is supported by the public API.
    table = ROOT / "surveys/industrial" / f"{repo}_tile_choices.csv"
    common = ["arch", "d", "dv", "element_bytes", "mask", "paged_non_tma", "softcap"]
    hopper = ["v_colmajor", "one_mma_wg", "block_m", "block_n", "pv_rs", "intra_wg_overlap"]
    ampere = ["sm86_or_89", "varlen_split", "append_kv", "block_m", "block_n", "warps", "stages", "q_in_regs"]
    fields = common + hopper[:2] + ampere[:3] + ["block_m", "block_n"] + hopper[4:] + ampere[5:]
    with table.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for line in lines:
            values = line.split(",")
            names = common + (hopper if values[0] == "sm90" else ampere)
            writer.writerow(dict(zip(names, values)))
(ROOT / "surveys/industrial/tile_equivalence.json").write_text(json.dumps(cases, indent=2) + "\n")
print(cases)
