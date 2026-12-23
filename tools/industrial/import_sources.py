"""Materialize the pinned FA2/FA3 forward source trees using handbook operand naming."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "cutlass-cute/industrial"
UPSTREAM = ROOT / "codex-output/upstream"
REPOS = {
    "vllm": (
        "vllm-flash-attention",
        "b995998b455d2490e7864671af5bec495d6f9739",
        "62750a2b75c802660e4894434dc55e839f322277",
    ),
    "sglang": (
        "sgl-flash-attn",
        "fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a",
        "7127592069c2fe01b041e174ba4345ef9b279671",
    ),
}
# These are CuTe partitions of source/destination operands, not raw pointers.
RENAMES = {
    "mQ": "gmem_q",
    "mK": "gmem_k",
    "mV": "gmem_v",
    "mO": "gmem_o",
    "mP": "gmem_p",
    "mQv": "gmem_qv",
    "mK_TMA": "gmem_k_tma",
    "mVt_TMA": "gmem_vt_tma",
    "mLSE": "gmem_lse",
    "gQ": "gmem_q_tile",
    "gK": "gmem_k_tile",
    "gV": "gmem_v_tile",
    "gO": "gmem_o_tile",
    "gP": "gmem_p_tile",
    "gQv": "gmem_qv_tile",
    "gLSE": "gmem_lse_tile",
    "gK_TMA": "gmem_k_tma_tile",
    "gVt_TMA": "gmem_vt_tma_tile",
    "sQ": "smem_q_tile",
    "sK": "smem_k_tile",
    "sV": "smem_v_tile",
    "sVt": "smem_vt_tile",
    "sVtNoSwizzle": "smem_vt_no_swizzle",
    "sO": "smem_o_tile",
    "sP": "smem_p_tile",
    "sQv": "smem_qv_tile",
    "sLSE": "smem_lse_tile",
    "tQgQ": "ld_gmem_q",
    "tQsQ": "st_smem_q",
    "tKgK": "ld_gmem_k",
    "tKsK": "st_smem_k",
    "tVgV": "ld_gmem_v",
    "tVsV": "st_smem_v",
    "tOgO": "st_gmem_o",
    "tOsO": "smem_o_copy",
    "tQgQ_": "ld_gmem_q_view",
    "tQsQ_": "st_smem_q_view",
    "tKgK_": "ld_gmem_k_view",
    "tKsK_": "st_smem_k_view",
    "tVgV_": "ld_gmem_v_view",
    "tVsV_": "st_smem_v_view",
    "tKgK_TMA": "ld_gmem_k_tma",
    "tKsK_TMA": "st_smem_k_tma",
    "tVgVt_TMA": "ld_gmem_v_tma",
    "tVsVt_TMA": "st_smem_vt_tma",
    "tQvgQv": "ld_gmem_qv",
    "tQvsQv": "st_smem_qv",
    "tKgK_cur": "ld_gmem_k_cur",
    "tKsK_cur": "st_smem_k_cur",
    "tVgV_cur": "ld_gmem_v_cur",
    "tVsV_cur": "st_smem_v_cur",
    "tKgKnew": "ld_gmem_k_new",
    "tVgVnew": "ld_gmem_v_new",
    "tKgKnew_": "ld_gmem_k_new_view",
    "tVgVnew_": "ld_gmem_v_new_view",
    "tKgKBlock": "ld_gmem_k_block",
    "tVgVBlock": "ld_gmem_v_block",
    "tKgKToken": "ld_gmem_k_token",
    "tVgVToken": "ld_gmem_v_token",
    "tKgKBlockData": "ld_gmem_k_block_data",
    "tVgVBlockData": "ld_gmem_v_block_data",
    "tKgKTokenData": "ld_gmem_k_token_data",
    "tVgVTokenData": "ld_gmem_v_token_data",
    "tKgK_data": "ld_gmem_k_data",
    "tVgV_data": "ld_gmem_v_data",
    "tSsQ": "ld_smem_q",
    "tSsK": "ld_smem_k",
    "tOsVt": "ld_smem_vt",
    "tOsP": "ld_smem_p",
    "tSsQ_copy_view": "ld_smem_q_copy_view",
    "tQcQ": "ld_gmem_q_coord",
    "tKVcKV": "ld_gmem_kv_coord",
    "tKVcKV_": "ld_gmem_kv_coord_view",
    "tKcK": "ld_gmem_k_coord",
    "tVcV": "ld_gmem_v_coord",
    "tOcO": "st_gmem_o_coord",
    "tQpQ": "ld_gmem_q_valid",
    "tKVpKV": "ld_gmem_kv_valid",
    "tKpK": "ld_gmem_k_valid",
    "tVpV": "ld_gmem_v_valid",
    "tOpO": "st_gmem_o_valid",
    "tSgS": "st_gmem_s",
    "tOgOaccum": "st_gmem_o_partial",
    "tOcOaccum": "st_gmem_o_partial_coord",
    "tOpOaccum": "st_gmem_o_partial_valid",
    "tOsOaccum": "smem_o_partial_copy",
    "tSrQ": "R_Q",
    "tSrK": "R_K",
    "tSrQ_copy_view": "R_Q_copy_view",
    "tSrQv": "R_Qv",
    "tOrV": "R_V",
    "tOrVt": "R_Vt",
    "tSrV": "R_V_score",
    "tOrP": "R_P",
    "tOrP_acc": "R_P_acc",
    "tSrS": "R_S",
    "tSrS_rowcol": "R_S_rowcol",
    "tOrO": "R_O",
    "tOrOaccum": "R_O_partial",
    "tOrOpartial": "R_O_partial_tile",
    "tOrO_rowcol": "R_O_rowcol",
    "tOrO_copy": "R_O_copy",
    "tOrO_out": "R_O_out",
    "acc_o": "R_O_acc",
    "acc_s": "R_S_acc",
    "tKrK": "R_K_copy",
    "tVrV": "R_V_copy",
    "tTranssVt": "ld_smem_vt_transpose",
    "tTranssV": "st_smem_v_transpose",
    "tTranssVt_": "ld_smem_vt_transpose_view",
    "tTranssV_": "st_smem_v_transpose_view",
    "tTransrV": "R_V_transpose",
    "tTransrV_64": "R_V_transpose_u64",
}
# Translate recurring structural comments, retain original detailed explanations and upstream copyright.
COMMENTS = {
    "Shared memory.": "共享内存.",
    "The thread index.": "CTA 内线程编号.",
    "The QKV matrices.": "Q/K/V 矩阵.",
    "The O matrix (output).": "O 输出矩阵.",
    "Prologue": "主循环预热: 先搬运初始 Q/K/V 分块.",
    "PREDICATES": "按逻辑坐标计算尾块有效性.",
    "Copy Atom retiling": "按 MMA fragment 重排 SMem copy atom.",
    "Set predicates for k bounds": "沿 head dim 计算列坐标并判断越界.",
    "Repeat the partitioning with identity layouts": "以相同 thread slice 划分 identity tensor, 得到每个元素的逻辑坐标.",
    "Construct identity layout for sQ and sK": "建立 Q/K tile 的逻辑坐标 tensor, 与实际 SMem layout 分开.",
    "Prepare the TMA loads": "准备 TMA: 逻辑 tile 坐标由 descriptor 提供, 选定 producer 提交整个 tile.",
    "Set up for transposing V, only used if Transpose_V": "FP8 V 转置准备: 从 Vt 的 SMem layout 经寄存器重排至 V 的 SMem layout.",
    "The number of heads.": "Q/KV 的 head 数量.",
    "The dimensions.": "实际与补齐后的矩阵维度.",
    "The scaling factors for the kernel.": "Softmax 缩放参数.",
    "The K_new and V_new matrices.": "需要追加到 KV Cache 的 K_new/V_new.",
    "Paged KV cache": "Paged KV Cache 的 page table 与 stride.",
    "Local window size": "局部注意力窗口范围.",
    "The pointer to the softmax sum.": "Softmax LSE 输出与 partial LSE 缓冲区.",
    "The stride between rows of O.": "O 的 row/head/batch stride, 单位为元素.",
    "The stride between rows of the Q, K and V matrices.": "Q/K/V 的 row/head/batch stride, 单位为元素.",
    "Input arguments": "Host 传入的参数.",
    "Kernel arguments": "实际 device kernel 参数.",
}
TOKEN = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\b[A-Za-z_]\w*\b')
PHASES = {
    "flash_fwd_kernel.h": "FA2: CTA 固定 Q tile, K/V 按 n_block 逆序遍历. QK -> mask/在线 softmax -> PV -> O/LSE. 同文件含 Split-KV 和跨 split combine.",
    "flash_fwd_sparse_kernel.h": "FA2 sparse: 读取 block/token 索引, 仅搬运选中的 K/V; QK/softmax/PV 和常规路径保持同样的 tile 数据流.",
    "flash_fwd_launch_template.h": "Forward launch: head dim、dtype、mask、tail、split/paged、softcap 等编译期分支在此分发; 保留各真实 tile/warp 组合.",
    "flash_fwd_sparse_launch_template.h": "FA2 sparse launch: 根据 head dim、因果语义及 tail/softcap 分发实际稀疏 kernel.",
    "mainloop_fwd_sm80.hpp": "SM80 collective: GMem tiled copy -> cp.async/SMem -> ldmatrix/MMA -> 在线 Softmax -> PV; 按 pipeline slot 和 residue 处理.",
    "mainloop_fwd_sm90_tma_gmma_ws.hpp": "SM90 collective: producer TMA/cp.async 以 mbarrier slot 提供 Q/K/V; consumer WGMMA SS/RS 与在线 Softmax/PV 重叠, FP8 可能包含 V 转置.",
    "flash_fwd_kernel_sm90.h": "Hopper CTA: warpgroup producer/consumer, register reallocation, tile scheduler 与 epilogue; 线程角色决定哪些同步协议参与.",
    "flash_fwd_kernel_sm80.h": "SM80 CTA: tile scheduler 调度 Q 行, mainloop 使用已选定的 MMA warp、stage 和 KV tile; epilogue 写回.",
    "flash_fwd_combine_kernel.h": "Split-KV combine: 按 query row 合并 partial LSE 并重缩放 partial O, 不直接相加各 split 的归一化结果.",
    "epilogue_fwd.hpp": "Epilogue: FP32 accumulator -> 转换/SMem or Reg 重排 -> GMem O 与 LSE, 支持 TMA 或线程写回.",
    "paged_kv.h": "Paged KV: 逻辑 token 行先除 page size 再查询 page id, 页内坐标与物理地址分开; producer 按 thread slice 读取.",
    "tile_scheduler.hpp": "分配 CTA 的 (m_block, head, batch, split); static/dynamic/varlen/persistent 路径依赖实际输入 shape.",
    "flash_prepare_scheduler.cu": "Varlen scheduler 预处理: 从真实 Q/K 长度及 split 配置生成 tile 计数和映射.",
    "tile_size.h": "基于架构、head dim、dtype 字节数、mask、paged 和 softcap 选择真实 tile、PV SS/RS、流水线或 warp 数.",
    "heuristics.h": "基于实际 tile 数、SM 数、KV 长度与占用率选择 Split-KV、PackGQA 等调度策略.",
    "softmax.h": "每个 lane 的 row fragment 先归约最大值和指数和, 在线更新 m/l 与 O 重缩放因子.",
    "rotary.h": "KV Cache append 时按逻辑 token/feature 位置应用 rotary embedding, 保持原来的 layout 与向量化路线.",
    "mask.h": "使用 tile 逻辑行列坐标形成 causal/local/tail mask, 包括 Q 与 K 序列长度不相等时的右对齐.",
    "block.h": "根据真实序列长度、mask、split id 推导当前 CTA 可访问的 KV tile 范围.",
    "block_info.h": "由 batch、cu_seqlens、实际序列长度计算 GMem 行偏移及 tile 边界.",
    "seqlen.h": "变长序列: 将 batch 局部逻辑行映射到 packed Q/K 的实际 GMem 行偏移.",
    "sm90_pipeline_no_cluster.hpp": "SM90 无 cluster pipeline: empty/full mbarrier 的 phase 与 TMA transaction bytes 控制 slot 复用.",
    "named_barrier.hpp": "warpgroup producer/consumer 及 epilogue 之间的 named barrier 编号与同步.",
    "kernel_traits.h": "FA2 模板 layout: tile shape、warp 数、MMA atom、GMem tiled copy 和 SMem swizzle 由参数共同决定.",
    "utils.h": "CuTe 通用 copy/GEMM 辅助: per-thread fragment、predicate、cp.async wait 和 ldmatrix 重排.",
    "static_switch.h": "Runtime 参数转到 constexpr 特化; 不省略原有 arch/dtype/shape/feature 分支.",
    "flash_api.cpp": "Host Forward API 与 dtype/head dim/split/varlen dispatch; shared training API 原样作为上游上下文.",
    "flash_api_sparse.cpp": "Host sparse Forward API 与稀疏 block/token shape dispatch.",
    "flash_api_torch_lib.cpp": "PyTorch 前端接口注册; 调用真实 forward dispatcher.",
    "flash_api_stable.cpp": "PyTorch stable ABI 接口注册; 调用真实 forward dispatcher.",
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def convert(text, path):
    changes = Counter()

    def replace(m):
        token = m.group()
        if token.startswith("//"):
            body = token[2:].strip()
            if body in COMMENTS:
                return "// " + COMMENTS[body]
            return token
        if token.startswith(("/*", '"', "'")):
            return token
        new = RENAMES.get(token, token)
        if new != token:
            changes[token] += 1
        return new

    changed = TOKEN.sub(replace, text)
    filename = path.name
    if filename in PHASES:
        note = PHASES[filename]
    elif path.suffix == ".cu" and "_hdim" in filename:
        note = "显式模板实例: 实际 architecture、head dimension、dtype、mask/split/paged/softcap/PackGQA 参数保留."
    else:
        note = "Forward 依赖: 保留实际参数、布局、类型及同步语义."
    # Add after the source content to preserve any source copyright and preprocessor placement.
    banner = "// Handbook: " + note + "\n"
    changed = banner + changed
    return changed, changes


def selected(rel):
    p = Path(rel)
    if rel.startswith("csrc/flash_attn/src/"):
        if "bwd" in p.name:
            return False
        return p.suffix in (".h", ".hpp", ".cuh", ".cu")
    if rel.startswith("hopper/instantiations/"):
        return p.name.startswith("flash_fwd_") and p.suffix == ".cu"
    if p.parent == Path("hopper"):
        return p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp") and "bwd" not in p.name
    if p.parent == Path("csrc/flash_attn"):
        return p.name.startswith("flash_api") and p.suffix == ".cpp"
    return rel.startswith("csrc/common/") and p.suffix == ".h"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifests = []
    for name, (dirname, pin, cutlass) in REPOS.items():
        source = UPSTREAM / dirname
        head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if head != pin:
            raise SystemExit(f"{name}: expected {pin}, got {head}")
        paths = subprocess.check_output(
            ["git", "-C", str(source), "ls-tree", "-r", "--name-only", pin], text=True
        ).splitlines()
        entries = []
        for rel in paths:
            if not selected(rel):
                continue
            src = source / rel
            # Sparse checkout may omit host helper headers; get exact blob from Git if necessary.
            orig = subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:{rel}"]).decode()
            dest = DEST / name / rel
            converted, changes = convert(orig, Path(rel))
            if args.check:
                if not dest.is_file():
                    raise SystemExit(f"missing {dest}")
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.write_text(converted)
            role = "instantiation" if "_hdim" in dest.name and dest.suffix == ".cu" else "source"
            entries.append(
                {
                    "path": rel,
                    "role": role,
                    "source_sha256": sha(orig),
                    "styled_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "initial_renames": sum(changes.values()),
                }
            )
        lic = DEST / name / "LICENSE"
        if not args.check:
            lic.write_bytes((source / "LICENSE").read_bytes())
        manifests.append(
            {"repo": name, "upstream": dirname, "commit": pin, "cutlass_commit": cutlass, "files": entries}
        )
        print(name, len(entries), sum(x["role"] == "instantiation" for x in entries), "instantiations")
    report = {"repositories": manifests}
    out = ROOT / "surveys/industrial/source_inventory.json"
    if args.check:
        old = json.loads(out.read_text())
        if old != report:
            raise SystemExit("source inventory or source hashes changed")
    else:
        out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
