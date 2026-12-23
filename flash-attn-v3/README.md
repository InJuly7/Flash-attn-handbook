# FlashAttention V3 / Hopper

- [fa3_wgmma_attention.cu](fa3_wgmma_attention.cu) - 一个 CTA、一个 warpgroup, 64 个 Q 行, 16 列 head dim, 3 块 16 行 KV. 以两条 WGMMA m64n8k16 计算 QK 和 PV, 共享内存物理布局、online softmax 和 FP32 O 逐块累计.
- [fa3_tma_wgmma_attention.cu](fa3_tma_wgmma_attention.cu) - FP16 / E4M3，D=128。TMA 双缓冲、SS QK、RS PV、FP8 V 转置、Split-KV 解码；[流水线图](figure/fa3_tma_pipeline.svg)，[H20 六组 A/B 实测](../results/handwritten/README.md)。
- [fa3_intra_overlap_attention.cu](fa3_intra_overlap_attention.cu) - D=64，SS PV，QK(n)/PV(n−1) 异步重叠，双 P slot 与真正的 `wait_group 1`。
- [fa3_ws_attention.cu](fa3_ws_attention.cu) - D=128 FP16/FP8，producer/consumer、setmaxnreg、双 consumer ping-pong、persistent/varlen、paged TMA/cp.async gather、append、多 Q Split-KV 和 page1 small-M 直接 grid。
- [fa3_cluster_attention.cu](fa3_cluster_attention.cu) - FP16 D=128，Cluster TMA multicast、SS/RS PV 与 TMA store epilogue。
- [CuTe 对应实现](../cutlass-cute/fa3/fa3_cute_attention.cu) - 相同输入规模, 用实际 CuTe Layout、TiledMMA 和 partition 替代手写描述符及 fragment 映射.

先掌握同步数据流, 再进入 [业界源码课程](../surveys/README.md#4-学习实现顺序) 的 TMA/mbarrier、producer/consumer、异步 GEMM-softmax 重叠与推理调度. 手写课程均使用 sm_90a。三种新增策略的 [异步流水线图](figure/fa3_strategy_pipelines.svg) 与 [上游对照、实测和覆盖表](../results/strategies/README.md)。

[WGMMA 线程/寄存器布局 SVG](figure/fa3_wgmma_layout.svg) 使用实际 Br/Bc/D、T0~T127 和 K-major 物理偏移. 可用 `python3 tools/draw_fa3_wgmma.py` 重新生成.
