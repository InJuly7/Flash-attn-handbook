"""Register workload cases from pinned vLLM/SGLang FA2, FA3 benchmarks and tests."""

from pathlib import Path
import json
import itertools
import re
from dispatch_cases import route

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "surveys/industrial/shape_cases.json"
cases = []


def add(source, b, sq, sk, h, d, dtype, causal, versions, **kw):
    key = f"b{b}-q{sq}-k{sk}-h{h}-d{d}-{dtype}-{'causal' if causal else 'full'}"
    extras = [f"{k}-{v}" for k, v in kw.items() if v not in (0, None, False, -1)]
    id = key + ("-" + "-".join(extras) if extras else "")
    cases.append(
        dict(
            id=id,
            source=source,
            batch=b,
            seqlen_q=sq,
            seqlen_k=sk,
            heads=h,
            heads_kv=h,
            head_dim=d,
            head_dim_v=kw.pop("head_dim_v", d),
            dtype=dtype,
            causal=causal,
            versions=versions,
            **kw,
        )
    )


# Both repositories' benchmark_flash_attention.py uses exactly this Cartesian product.
for (b, s), d, causal in itertools.product(
    [(32, 512), (16, 1024), (8, 2048), (4, 4096), (2, 8192), (1, 16384)], (64, 128), (False, True)
):
    add(
        ["both:benchmarks/benchmark_flash_attention.py:72-96"],
        b,
        s,
        s,
        2048 // d,
        d,
        "fp16",
        causal,
        [2, 3],
        num_splits=1,
    )

# FA2 output correctness test: actual head sizes, not just compiled rounded buckets.
for idx, (d, dtype) in enumerate(
    itertools.product([32, 40, 59, 64, 96, 111, 128, 160, 192, 224, 256], ["fp16", "bf16"])
):
    sq, sk = [(113, 203), (128, 217), (1024, 1023), (256, 512), (512, 256), (1024, 1024), (108, 256)][idx % 7]
    add(
        ["both:tests/test_flash_attn.py:test_flash_attn_output"],
        4,
        sq,
        sk,
        6,
        d,
        dtype,
        idx % 2 == 1,
        [2],
        num_splits=1,
    )

# FA3 dense/causal test cases cover every equal head-dimension bucket and all three dtypes.
for d, dtype, causal in itertools.product([64, 96, 128, 192, 256], ["fp16", "bf16", "e4m3"], [False, True]):
    index = (d // 32 + int(causal)) % 5
    sq, sk = [(64, 128), (113, 203), (1023, 1024), (1024, 1024), (256, 512)][index]
    add(
        ["both:hopper/test_flash_attn.py:test_flash_attn_output"],
        9,
        sq,
        sk,
        16,
        d,
        dtype,
        causal,
        [3],
        num_splits=1,
    )

# Native asymmetric V dims when supported by both; no extra Qv/latent input.
add(
    ["both:hopper/test_flash_attn.py:test_flash_attn_output"],
    9,
    128,
    192,
    16,
    192,
    "bf16",
    False,
    [3],
    head_dim_v=128,
    num_splits=1,
)
# Causal all-masked prefix / uneven sequence / one query and local window.
for sq, sk, dtype in [(239, 1, "bf16"), (799, 3, "fp16"), (1, 1, "bf16"), (1024, 1023, "e4m3")]:
    add(
        ["both:hopper/test_flash_attn.py:test_flash_attn_output"],
        9,
        sq,
        sk,
        16,
        128,
        dtype,
        True,
        [3],
        num_splits=1,
    )
# Runtime branches from upstream local, softcap, varlen, split-KV and page tests.
for dtype in ("fp16", "bf16", "e4m3"):
    versions = [3] if dtype == "e4m3" else [2, 3]
    add(
        [
            "both:tests/test_flash_attn.py:test_flash_attn_output",
            "both:hopper/test_flash_attn.py:test_flash_attn_output",
        ],
        4,
        113,
        203,
        6,
        128,
        dtype,
        False,
        versions,
        num_splits=1,
        window_left=64,
        window_right=32,
    )
    add(
        [
            "both:tests/test_flash_attn.py:test_flash_attn_output",
            "both:hopper/test_flash_attn.py:test_flash_attn_output",
        ],
        4,
        256,
        512,
        4,
        128,
        dtype,
        True,
        versions,
        num_splits=1,
        softcap=50.0,
    )
    add(
        ["both:hopper/test_flash_attn.py:test_flash_attn_varlen_output"],
        4,
        257,
        384,
        6,
        128,
        dtype,
        True,
        versions,
        num_splits=1,
        varlen=True,
    )
    for splits in (1, 4, 16):
        add(
            [
                "both:hopper/benchmark_split_kv.py:main",
                "both:hopper/test_flash_attn.py:test_flash_attn_kvcache",
            ],
            4,
            1,
            4096,
            16,
            128,
            dtype,
            True,
            versions,
            num_splits=splits,
            force_split=True,
        )
    for page_size in (1, 128, 256):
        add(
            ["both:hopper/test_flash_attn.py:test_flash_attn_kvcache"],
            4,
            1,
            4096,
            16,
            128,
            dtype,
            True,
            versions if page_size == 256 else [3],
            num_splits=4,
            page_size=page_size,
            force_split=True,
        )
add(
    ["both:hopper/test_flash_attn.py:test_flash_attn_output"],
    9,
    128,
    192,
    16,
    128,
    "e4m3",
    False,
    [3],
    v_colmajor=True,
    num_splits=1,
)
for dtype, paged, splits in itertools.product(("fp16", "bf16"), (False, True), (1, 4)):
    add(
        ["both:hopper/test_flash_attn.py:test_flash_attn_kvcache"],
        2,
        4,
        1024,
        8,
        128,
        dtype,
        True,
        [3],
        num_splits=splits,
        page_size=128 if paged else 0,
        append_kv=4,
    )

# Exhaustive top-level FA2 MHA dtype / head bucket / causal coverage, including the
# single-split aligned path distinct from multi-split in the vLLM fork.
for d, dtype, causal in itertools.product((32, 64, 96, 128, 192, 256), ("fp16", "bf16"), (False, True)):
    add(
        ["both:tests/test_flash_attn.py:test_flash_attn_output"],
        4,
        200,
        384,
        6,
        d,
        dtype,
        causal,
        [2],
        num_splits=1,
    )
    for splits in (1, 4):
        add(
            ["both:tests/test_flash_attn.py:test_flash_attn_kvcache"],
            2,
            4,
            2048,
            16,
            d,
            dtype,
            causal,
            [2],
            num_splits=splits,
            force_split=True,
        )

# Cover every Hopper equal-head-dim explicit feature tuple. For split modes,
# force the specified split count; the source's internal causal/local dispatch
# chooses the actual tile. A page_size of 128/256 is legal for FA3 decode;
# a short query forces the non-TMA page path.
for d, dtype, paged, split, softcap in itertools.product(
    (64, 96, 128, 192, 256), ("fp16", "bf16", "e4m3"), (False, True), (False, True), (False, True)
):
    add(
        [
            "both:hopper/test_flash_attn.py:test_flash_attn_kvcache",
            "both:hopper/test_flash_attn.py:test_flash_attn_output",
        ],
        2,
        4 if (paged or split) else 128,
        1024,
        16,
        d,
        dtype,
        True,
        [3],
        num_splits=4 if split else 1,
        page_size=128 if paged else 0,
        softcap=50.0 if softcap else 0.0,
    )
# Separate varlen equal-H path can use the PackGQA specialization in SGLang.
for d, dtype in itertools.product((64, 96, 128, 192, 256), ("fp16", "bf16", "e4m3")):
    add(
        ["both:hopper/test_flash_attn.py:test_flash_attn_varlen_output"],
        2,
        113,
        203,
        16,
        d,
        dtype,
        True,
        [3],
        num_splits=1,
        varlen=True,
    )
# TMA paged KV requires enough Q rows and page size divisible by actual tile N.
for dtype in ("fp16", "bf16"):
    add(
        [
            "both:hopper/flash_api.cpp:get_pagedkv_tma",
            "both:hopper/test_flash_attn.py:test_flash_attn_kvcache",
        ],
        2,
        256,
        1024,
        16,
        128,
        dtype,
        True,
        [3],
        num_splits=1,
        page_size=128,
        paged_tma=True,
    )
# Equal MHA head counts with asymmetric V projection; no Qv or MLA latent cache.
for dtype in ("fp16", "bf16", "e4m3"):
    for paged, split, softcap in itertools.product((False, True), (False, True), (False, True)):
        add(
            [
                "both:hopper/flash_api.cpp:run_mha_fwd",
                "both:hopper/test_flash_attn.py:test_flash_attn_output",
            ],
            2,
            4 if (paged or split) else 128,
            1024,
            16,
            192,
            dtype,
            True,
            [3],
            head_dim_v=128,
            num_splits=4 if split else 1,
            page_size=128 if paged else 0,
            softcap=50.0 if softcap else 0.0,
        )

# vLLM FA2 has a separate block+token sparse forward entrypoint and explicit TUs.
for dtype, causal in itertools.product(("fp16", "bf16"), (False, True)):
    add(
        ["vllm:tests/test_vllm_flash_attn.py:test_sparse_attention"],
        2,
        129,
        1024,
        4,
        128,
        dtype,
        causal,
        [2],
        num_splits=1,
        sparse=True,
        sparse_blocks=7,
        repo_only="vllm",
    )
    add(
        ["vllm:tests/test_vllm_flash_attn.py:test_sparse_attention"],
        2,
        65,
        129,
        2,
        128,
        dtype,
        causal,
        [2],
        num_splits=1,
        sparse=True,
        sparse_blocks=1,
        sparse_stride=2,
        repo_only="vllm",
    )

# Cover each concrete Hopper instantiation, including the optional PackGQA
# override with Hq=Hkv and legal asymmetric QK/V projection dimensions.
covered = {
    (repo, route(repo, version, case)["source"])
    for case in cases
    for repo in ("vllm", "sglang")
    if case.get("repo_only", repo) == repo
    for version in case["versions"]
}
inventory = json.loads((OUT.parent / "dispatch_inventory.json").read_text())["entries"]
for entry in inventory:
    repo, filename = entry["repo"], entry["file"]
    if entry["arch"] != "sm90" or entry["aggregate_includes"] or (repo, filename) in covered:
        continue
    match = re.fullmatch(
        r"flash_fwd_hdim(\d+)(?:_(\d+))?_(fp16|bf16|e4m3)(.*?)_sm90\.cu", Path(filename).name
    )
    if not match:
        raise ValueError(filename)
    d, dv, dtype, flags = match.groups()
    d = int(d)
    dv = int(dv) if dv else d
    paged, split, softcap, pack = (flag in flags for flag in ("_paged", "_split", "_softcap", "_packgqa"))
    add(
        [
            f"{repo}:hopper/flash_api.cpp:run_mha_fwd",
            f"{repo}:hopper/test_flash_attn.py:test_flash_attn_output",
        ],
        2,
        4 if (paged or split) else 128,
        1024,
        16,
        d,
        dtype,
        True,
        [3],
        head_dim_v=dv,
        num_splits=4 if split else 1,
        page_size=128 if paged else 0,
        softcap=50.0 if softcap else 0.0,
        pack_gqa=pack or paged or split,
        dispatch_variant="pack" if pack else "regular",
        repo_only=repo,
    )
    assert route(repo, 3, cases[-1])["source"] == filename, (repo, filename, cases[-1])

# Runtime uneven head dimensions must still dispatch to the correct bucket.
for dtype, d in itertools.product(("fp16", "bf16", "e4m3"), (32, 48, 80, 112, 160, 224)):
    add(
        ["both:hopper/test_flash_attn.py:test_flash_attn_output"],
        2,
        113,
        203,
        8,
        d,
        dtype,
        True,
        [3],
        num_splits=1,
        pack_gqa=False,
        dispatch_variant="uneven",
    )

# vLLM's shipped FA3 configuration compiles VARLEN_ONLY, PACKGQA_ONLY,
# DISABLE_CLUSTER and DISABLE_APPENDKV. Validate the real inference profile
# as well as the broader full-source set above.
for d, dtype in itertools.product((64, 96, 128, 192, 256), ("fp16", "bf16", "e4m3")):
    add(
        ["vllm:CMakeLists.txt:_vllm_fa3_C", "vllm:hopper/test_flash_attn.py:test_flash_attn_varlen_output"],
        4,
        257,
        384,
        8,
        d,
        dtype,
        True,
        [3],
        num_splits=1,
        varlen=True,
        package_profile=True,
        repo_only="vllm",
    )
for dtype, page, splits in itertools.product(("fp16", "bf16", "e4m3"), (0, 128), (1, 4)):
    add(
        ["vllm:CMakeLists.txt:_vllm_fa3_C", "vllm:hopper/test_flash_attn.py:test_flash_attn_kvcache"],
        4,
        4,
        4096,
        16,
        128,
        dtype,
        True,
        [3],
        num_splits=splits,
        page_size=page,
        force_split=True,
        package_profile=True,
        repo_only="vllm",
    )

ids = [x["id"] for x in cases]
assert len(ids) == len(set(ids)), "duplicate workload ids"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(
    json.dumps(
        {
            "source_snapshots": {
                "vllm": "b995998b455d2490e7864671af5bec495d6f9739",
                "sglang": "fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a",
            },
            "notes": "B,H,N,D from published benchmark products or parameterized test domains; explicit split and local cases select representative values in those domains. MHA with Hq=Hkv. FA2 has no FP8 and requires QK head dimensions aligned after padding. Some source API combinations require padding/adaptation; actual test support tracked separately.",
            "cases": cases,
        },
        indent=2,
    )
    + "\n"
)
print(len(cases), "distinct workload combinations")
