"""Map each workload to the original generated forward instantiation (not a generic demo)."""

from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
SURVEY = ROOT / "surveys/industrial"
SOURCES = ROOT / "cutlass-cute/industrial"


def bucket(d, versions):
    return next(
        x for x in ([32, 64, 96, 128, 192, 256] if versions == 2 else [64, 96, 128, 192, 256]) if d <= x
    )


def route(repo, version, case):
    d = (case["head_dim"] + 7) // 8 * 8 if version == 2 else case["head_dim"]
    dim = bucket(d, version)
    dtype = case["dtype"]
    causal = case["causal"] and case["seqlen_q"] != 1 if version == 2 else case["causal"]
    split = case.get("num_splits", 1) > 1 or case.get("force_split", False) or bool(case.get("page_size", 0))
    softcap = case.get("softcap", 0) > 0
    if version == 2:
        sparse = case.get("sparse", False)
        template = f"flash_fwd_{'sparse_' if sparse else 'split_' if split else ''}hdim{dim}_{dtype}{'_causal' if causal else ''}_sm80.cu"
        source = f"csrc/flash_attn/src/{template}"
        files = [source]
        if split and repo == "vllm":
            files.append(source.replace("split_hdim", "split_align_hdim"))
        return dict(
            version=2,
            source=source,
            files=files,
            dim=dim,
            dim_v=dim,
            causal=causal,
            split=split,
            paged=False,
            softcap=False,
            pack=False,
            sparse=sparse,
        )
    dv = case["head_dim_v"]
    if dim == 64 and dv > 64:
        dimv = 512 if dv > 256 else 256
    else:
        dimv = 128 if dim == 192 and dv <= 128 else dim
    paged = bool(case.get("page_size", 0)) and not case.get(
        "paged_tma", False
    )  # non-TMA selection; paged_tma cases use regular TMA path
    split = case.get("num_splits", 1) > 1
    # Full-source build profile: vLLM and SGLang use PackGQA for non-TMA paging/split,
    # and the vLLM package additionally builds equal-D paths only with PackGQA.
    # For source-complete comparisons choose actual default PackGQA branch for vLLM.
    pack = split or paged or case.get("pack_gqa", repo == "vllm" or case.get("varlen", False))
    dim_name = f"{dim}_{dimv}" if dimv != dim else str(dim)
    name = f"flash_fwd_hdim{dim_name}_{dtype}{'_paged' if paged else ''}{'_split' if split else ''}{'_softcap' if softcap else ''}{'_packgqa' if pack and not (paged or split) else ''}_sm90.cu"
    source = f"hopper/instantiations/{name}"
    files = [source, "hopper/flash_prepare_scheduler.cu"]
    if split:
        files.append("hopper/flash_fwd_combine.cu")
    return dict(
        version=3,
        source=source,
        files=files,
        dim=dim,
        dim_v=dimv,
        causal=False,
        split=split,
        paged=paged,
        softcap=softcap,
        pack=pack,
        v_colmajor=case.get("v_colmajor", False),
        package_profile=case.get("package_profile", False),
    )


def main():
    cases = json.loads((SURVEY / "shape_cases.json").read_text())["cases"]
    routes = []
    exception_file = SURVEY / "profile_exceptions.json"
    exceptions = (
        {(r["repo"], r["source"]) for r in json.loads(exception_file.read_text())}
        if exception_file.exists()
        else set()
    )
    for case in cases:
        for repo in ("vllm", "sglang"):
            if case.get("repo_only") and case["repo_only"] != repo:
                continue
            for version in case["versions"]:
                spec = route(repo, version, case)
                missing = [p for p in spec["files"] if not (SOURCES / repo / p).is_file()]
                if missing:
                    raise ValueError((case["id"], repo, missing))
                # Route ID must include version/source as well as compile-time dimensions.
                key = f"fa{version}-{Path(spec['source']).stem}"
                if spec.get("v_colmajor"):
                    key += "-vcolmajor"
                if case.get("append_kv"):
                    key += "-append"
                if spec.get("package_profile"):
                    key += "-vllm-package"
                if (repo, spec["source"]) in exceptions:
                    spec["selected_mha"] = True
                    key += "-selected-mha"
                routes.append({"case_id": case["id"], "repo": repo, "key": key, "spec": spec})
    (SURVEY / "dispatch_cases.json").write_text(
        json.dumps(
            {
                "profile": "source-complete CUDA forward; vLLM equal-D uses PackGQA, features available rather than package's VARLEN_ONLY restriction; explicit split counts",
                "routes": routes,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        len(routes),
        "case routes,",
        len({(x["repo"], x["key"]) for x in routes}),
        "distinct source instantiations",
    )


if __name__ == "__main__":
    main()
