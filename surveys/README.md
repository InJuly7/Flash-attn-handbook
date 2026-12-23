# 业界 FlashAttention 正向源码调查

本次先固定四个仓库的源码版本, 选出正向 MHA 的入口、mainloop、数据搬运、softmax、调度和写回路径. 已将源码 blob 与行数登记到 [sources.json](sources.json). 本地 checkout 与以后逐 PR diff 放在 codex-output/upstream/. 三个 FlashAttention 仓库使用 BSD-3-Clause, hpc-ops 使用 MIT, 许可证路径也已登记. 下述是第一轮阅读入口, 后续按实际机制重写成教学 kernel.

后续完整的 vLLM / SGLang 改写实现与 shape/dtype 调度矩阵见 [工业源码调查](industrial/README.md).

## 上游版本

| 仓库 | 固定 commit | 阅读方向 |
| --- | --- | --- |
| Dao-AILab | [0d037635](https://github.com/Dao-AILab/flash-attention/tree/0d0376354223f4be5ce48fb373f44753164431f9) | FA2/FA3 主线, 经典 mainloop |
| vLLM fork | [b995998b](https://github.com/vllm-project/flash-attention/tree/b995998b455d2490e7864671af5bec495d6f9739) | Hopper 调度及在线推理改动 |
| SGLang fork | [fc8cbad6](https://github.com/sgl-project/sgl-flash-attn/tree/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a) | FA3 Forward/Combine 改动 |
| Tencent/hpc-ops | [8c9e523b](https://github.com/Tencent/hpc-ops/tree/8c9e523be52e7ed59fb83b4d1f35f82d80408149) | Hopper BF16/FP8 Prefill 与 Decode |

## 1. Dao-AILab 主线

按调用顺序阅读:

- [FA2 forward kernel](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/csrc/flash_attn/src/flash_fwd_kernel.h#L57) - Q rowblock、Split-KV (L508)、combine (L1123).
- [FA3 launch](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_fwd_launch_template.h#L31) → [CTA kernel](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_fwd_kernel_sm90.h#L309) - producer 和 consumer 的寄存器分配、循环调度和 epilogue.
- [FA3 mainloop](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L1170) - WGMMA wait、QK/softmax/PV overlap、FP16/BF16/FP8.
- [Softmax](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/softmax.h#L93) → [Epilogue](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/epilogue_fwd.hpp#L25).
- [PagedKVManager](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/paged_kv.h#L135)、[Tile Scheduler](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/tile_scheduler.hpp#L141)、[Split combine](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_fwd_combine_kernel.h#L433) - 推理 KV cache, varlen 与 Split-KV.

## 2. vLLM / SGLang fork 的第一轮对比

在固定版本之间比较源码正文, 先学共同机制, 对差异单独建立实验.

- vLLM 的 [CTA kernel](https://github.com/vllm-project/flash-attention/blob/b995998b455d2490e7864671af5bec495d6f9739/hopper/flash_fwd_kernel_sm90.h#L85) 增加 Varlen BF16/FP16 producer 寄存器预算选择; [combine](https://github.com/vllm-project/flash-attention/blob/b995998b455d2490e7864671af5bec495d6f9739/hopper/flash_fwd_combine_kernel.h#L245) 增加 M/batch 线性化调度. 优先用于变长及 Split-KV 课程.
- SGLang 的同版本快照中 `flash_fwd_kernel_sm90.h`、`softmax.h`、`paged_kv.h`、`tile_scheduler.hpp` 与此 Dao 快照正文一致; [mainloop](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L776) 的 V 转置路径及 [combine](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/flash_fwd_combine_kernel.h) 存在实际差异.
- fork 的其他路径按 MHA scope 过滤, 例如 OnlyQv、MLA、PackGQA 专用分组不纳入本课程. 以上比较描述固定快照之间的差异, 还未追溯每项差异的 PR 归属.

## 3. Tencent/hpc-ops

与 FA3 主线交叉学习 Hopper 上的正向推理场景.

- [Prefill kernels](https://github.com/Tencent/hpc-ops/blob/8c9e523be52e7ed59fb83b4d1f35f82d80408149/src/attention/prefill/sm90/kernels.cuh#L219) - BF16 Warp Specialization, L574 KV cache, L970/L1463 两种 FP8 scale, L1982/L2562 block-sparse, L3157/L3457 multistage. L97/L171 更新 TMA descriptor.
- [Decode BF16 动态 Split-KV](https://github.com/Tencent/hpc-ops/blob/8c9e523be52e7ed59fb83b4d1f35f82d80408149/src/attention/decode/sm90/dynamic/smallm_bf16_dim128_dynamic_splitk_kernels.cuh#L30) - small-M decode. 对照同目录 FP8 及 static kernel.
- [任务分配](https://github.com/Tencent/hpc-ops/blob/8c9e523be52e7ed59fb83b4d1f35f82d80408149/src/attention/decode/sm90/assign_task.cu#L42) 和 [Split-KV combine](https://github.com/Tencent/hpc-ops/blob/8c9e523be52e7ed59fb83b4d1f35f82d80408149/src/attention/decode/sm90/splitk_combine_kernels.cuh#L142) - 静态/动态负载与 partial output 合并.

## 4. 学习实现顺序

基础和已有 FA1/FA2 → FA3 WGMMA MHA → TMA 双缓冲 FP16/FP8 → Intra-WG GEMM-softmax overlap → warp specialization、persistent scheduler、varlen/paged KV 与 Split-KV → cluster multicast、TMA O epilogue。课程入口见 [FA3](../flash-attn-v3/README.md)，实测覆盖见 [策略对照](../results/strategies/README.md)。

新增课程按实际依赖放入手写 CUDA/inline PTX 或 cutlass-cute/ 目录. 共用机制通过课程 ID 关联多份来源. 后续上游 PR 调查围绕 Hopper MHA 正向路径进行.
