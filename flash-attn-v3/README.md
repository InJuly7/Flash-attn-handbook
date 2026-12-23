# FlashAttention V3 / Hopper

- [fa3_wgmma_attention.cu](fa3_wgmma_attention.cu) - 一个 CTA、一个 warpgroup, 64 个 Q 行, 16 列 head dim, 3 块 16 行 KV. 以两条 WGMMA m64n8k16 计算 QK 和 PV, 共享内存物理布局、online softmax 和 FP32 O 逐块累计.
- [fa3_tma_wgmma_attention.cu](fa3_tma_wgmma_attention.cu) - FP16 / E4M3，D=128。TMA 双缓冲、SS QK、RS PV、FP8 V 转置、Split-KV 解码；[流水线图](figure/fa3_tma_pipeline.svg)，[H20 六组 A/B 实测](../results/handwritten/README.md)。
- [CuTe 对应实现](../cutlass-cute/fa3/fa3_cute_attention.cu) - 相同输入规模, 用实际 CuTe Layout、TiledMMA 和 partition 替代手写描述符及 fragment 映射.

先掌握同步数据流, 再进入 [业界源码课程](../surveys/README.md#4-学习实现顺序) 的 TMA/mbarrier、producer/consumer、异步 GEMM-softmax 重叠与推理调度. 三个实验均使用 sm_90a。当前手写完整实现验证连续 BSHD、D=128 的固定形状 MHA。

[WGMMA 线程/寄存器布局 SVG](figure/fa3_wgmma_layout.svg) 使用实际 Br/Bc/D、T0~T127 和 K-major 物理偏移. 可用 `python3 tools/draw_fa3_wgmma.py` 重新生成.
