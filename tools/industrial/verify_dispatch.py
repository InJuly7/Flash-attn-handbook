"""Run the pinned host dispatcher with recording stubs instead of CUDA launches."""

import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SURVEY = ROOT / "surveys/industrial"
OUT = ROOT / "codex-output/industrial/host-dispatch"


def function(text, name, templated=False):
    # The original function's body (including all preprocessor guards) is
    # compiled unchanged. Only the final CUDA launch entrypoint is a recorder.
    pattern = (r"template\s*<[^>]+>\s*" if templated else "") + rf"void {name}\("
    match = re.search(pattern, text)
    start = match.start()
    opening = text.index("{", match.end())
    depth = 0
    for index in range(opening, len(text)):
        character = text[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise ValueError(name)


PROLOGUE = r"""
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#define TORCH_CHECK(cond, ...) if (!(cond)) throw std::runtime_error("TORCH_CHECK")
#define STD_TORCH_CHECK TORCH_CHECK
namespace cutlass { struct half_t {}; struct bfloat16_t {}; struct float_e4m3_t {}; }
using cudaStream_t = int;
struct Flash_fwd_params {
    int arch = 90, d = 0, dv = 0, num_splits = 1;
    bool is_bf16 = false, is_e4m3 = false, is_causal = false;
    bool page_table = false, pagedkv_tma = false, pack_gqa = false;
    float softcap = 0;
};
using Flash_fwd_params_sparse = Flash_fwd_params;
#include "static_switch.h"
template<class T> constexpr int dtype() {
    return std::is_same_v<T, cutlass::half_t> ? 0 : std::is_same_v<T, cutlass::bfloat16_t> ? 1 : 2;
}
"""
FA2_STUB = r"""
template<class T, int D, bool C>
void run_mha_fwd_(Flash_fwd_params&, int) { std::cout << dtype<T>() << ' ' << D << ' ' << C << " 0 0\n"; }
template<class T, int D, bool C>
void run_mha_fwd_splitkv_dispatch(Flash_fwd_params&, int) { std::cout << dtype<T>() << ' ' << D << ' ' << C << " 1 0\n"; }
template<class T, int D, bool C>
void run_mha_fwd_sparse_(Flash_fwd_params&, int) { std::cout << dtype<T>() << ' ' << D << ' ' << C << " 0 1\n"; }
"""
FA3_STUB = r"""
template<int Arch, class T, int D, int DV, bool Split, bool Page, bool Softcap, bool Pack>
void run_mha_fwd_(Flash_fwd_params&, int) {
    std::cout << Arch << ' ' << dtype<T>() << ' ' << D << ' ' << DV << ' ' << Split << ' ' << Page << ' ' << Softcap << ' ' << Pack << '\n';
}
"""
MAIN = r"""
int main() {
    Flash_fwd_params p;
    int type, force, sparse;
    while (std::cin >> type >> p.d >> p.dv >> p.is_causal >> p.num_splits >> p.page_table >> p.pagedkv_tma >> p.softcap >> p.pack_gqa >> force >> sparse) {
        p.is_bf16 = type == 1;
        p.is_e4m3 = type == 2;
        DISPATCH
    }
}
"""


def program(source, version, repo):
    directory = source / ("csrc/flash_attn" if version == 2 else "hopper")
    api = (directory / "flash_api.cpp").read_text()
    pieces = [PROLOGUE, FA2_STUB if version == 2 else FA3_STUB]
    if version == 3 and repo == "sglang":
        pieces.append(function(api, "run_mha_fwd_constexpr", templated=True))
    pieces.append(function(api, "run_mha_fwd"))
    if version == 2:
        if repo == "vllm":
            pieces.append(function((directory / "flash_api_sparse.cpp").read_text(), "run_mha_fwd_sparse"))
            dispatch = "if (sparse) run_mha_fwd_sparse(p, 0, force); else run_mha_fwd(p, 0, force);"
        else:
            dispatch = "run_mha_fwd(p, 0, force);"
    else:
        dispatch = "run_mha_fwd(p, 0);"
    pieces.append(MAIN.replace("DISPATCH", dispatch))
    return "\n".join(pieces), directory / "src" if version == 2 else directory


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Only the host exception macro is stubbed. Dispatch switches are loaded
    # directly from each pinned original and each reformatted header.
    compat = OUT / "torch/headeronly/util"
    compat.mkdir(parents=True, exist_ok=True)
    (compat / "Exception.h").write_text("#pragma once\n")
    shapes = {c["id"]: c for c in json.loads((SURVEY / "shape_cases.json").read_text())["cases"]}
    all_routes = json.loads((SURVEY / "dispatch_cases.json").read_text())["routes"]
    records = []
    profiles = [
        (repo, upstream, version, "full-source")
        for repo, upstream in (("vllm", "vllm-flash-attention"), ("sglang", "sgl-flash-attn"))
        for version in (2, 3)
    ]
    profiles.append(("vllm", "vllm-flash-attention", 3, "package"))
    for repo, upstream, version, profile in profiles:
        cases = [
            r
            for r in all_routes
            if r["repo"] == repo
            and r["spec"]["version"] == version
            and bool(r["spec"].get("package_profile")) == (profile == "package")
        ]
        inputs, expected = [], []
        for r in cases:
            c, s = shapes[r["case_id"]], r["spec"]
            dtype = {"fp16": 0, "bf16": 1, "e4m3": 2}[c["dtype"]]
            d = (c["head_dim"] + 7) // 8 * 8 if version == 2 else c["head_dim"]
            dv = c["head_dim_v"]
            causal = s["causal"] if version == 2 else c["causal"]
            splits = c.get("num_splits", 1)
            paged = bool(c.get("page_size", 0))
            softcap = c.get("softcap", 0)
            force = c.get("force_split", False) or paged
            sparse = c.get("sparse", False)
            inputs.append(
                " ".join(
                    str(int(x))
                    for x in (
                        dtype,
                        d,
                        dv,
                        causal,
                        splits,
                        paged,
                        c.get("paged_tma", False),
                        softcap,
                        s["pack"],
                        force,
                        sparse,
                    )
                )
            )
            if version == 2:
                expected.append([dtype, s["dim"], int(causal), int(s["split"]), int(sparse)])
            else:
                expected.append(
                    [
                        90,
                        dtype,
                        s["dim"],
                        s["dim_v"],
                        int(s["split"]),
                        int(s["paged"]),
                        int(s["softcap"]),
                        int(s["pack"]),
                    ]
                )
        results = {}
        for side, source in (
            ("baseline", ROOT / "codex-output/upstream" / upstream),
            ("styled", ROOT / "cutlass-cute/industrial" / repo),
        ):
            code, includes = program(source, version, repo)
            prefix = OUT / f"{repo}-fa{version}-{profile}-{side}"
            cpp = prefix.with_suffix(".cpp")
            cpp.write_text(code)
            flags = (
                [
                    "-DFLASHATTENTION_PACKGQA_ONLY",
                    "-DFLASHATTENTION_DISABLE_SM8x",
                    "-DFLASHATTENTION_VARLEN_ONLY",
                    "-DFLASHATTENTION_DISABLE_CLUSTER",
                    "-DFLASHATTENTION_DISABLE_APPENDKV",
                    "-DFLASHATTENTION_DISABLE_UNEVEN_K",
                ]
                if profile == "package"
                else []
            )
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O1",
                    "-I",
                    str(OUT),
                    "-I",
                    str(includes),
                    *flags,
                    str(cpp),
                    "-o",
                    str(prefix),
                ],
                check=True,
            )
            result = subprocess.check_output([str(prefix)], input="\n".join(inputs) + "\n", text=True)
            results[side] = [list(map(int, line.split())) for line in result.splitlines()]
            for index, (got, want) in enumerate(zip(results[side], expected)):
                if got != want:
                    raise AssertionError((repo, version, side, cases[index], got, want))
            assert len(results[side]) == len(expected)
        assert results["baseline"] == results["styled"]
        records.append(
            {
                "repo": repo,
                "version": version,
                "profile": profile,
                "routes": len(cases),
                "same_original_styled": True,
                "same_planned_dispatch": True,
            }
        )
    (SURVEY / "host_dispatch_equivalence.json").write_text(json.dumps(records, indent=2) + "\n")
    print(records)


if __name__ == "__main__":
    main()
