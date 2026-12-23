"""Build an isolated compatibility overlay for the pinned opt-in FP8 V layout.

The original full-source build remains untouched. Both pinned forks use a
column-major StrideV type for inactive row-major KV-append/Qv fields; compiling
with FLASHATTENTION_ENABLE_VCOLMAJOR fails even before launch. The overlay uses
row-major types for those fields and a dummy row-major stride for the unused
non-TMA PagedKVManager. AppendKV is disabled for the optional V profile.
"""

from pathlib import Path
import fcntl
import re
import shutil

ROOT = Path(__file__).resolve().parent


def ensure_overlay(repo, side):
    home = ROOT / repo
    source = home / side
    target = home / (side + "_vcolmajor")
    lock = target.with_suffix(".lock")
    with lock.open("w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        if target.exists():
            return target
        temporary = target.with_suffix(".tmp")
        if temporary.exists():
            shutil.rmtree(temporary)
        shutil.copytree(source, temporary)
        path = temporary / "hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp"
        text = path.read_text()
        text, new_v = re.subn(r"StrideV const stride_V_new;", "StrideQK const stride_V_new;", text)
        text, qv = re.subn(r"StrideV const stride_Qv;", "StrideQK const stride_Qv;", text)
        text, page = re.subn(
            r"(params\.ptr_V,\s*params\.headdim_v,\s*)params\.stride_V,",
            r"\1cute::conditional_return<V_colmajor>(params.stride_K, params.stride_V),",
            text,
        )
        assert (new_v, qv, page) == (2, 1, 2), (repo, side, new_v, qv, page)
        path.write_text(text)
        temporary.rename(target)
    return target
