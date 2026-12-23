# FA3 常见策略覆盖与 H20 实测

范围为前向 MHA，FP16 / E4M3。原 6 组固定形状的手写 CUDA 性能实验保留；新增三个课程，覆盖 16 组策略 A/B（15 个不同 shape/dtype），合计 19 个不同 shape/dtype。18 个独立 CPU double reference 配置全部通过。

## 1. 策略覆盖

| 机制 | 课程入口 | 实际变化 |
| --- | --- | --- |
| WGMMA、SW128 TMA、online softmax、固定 shape Split-KV | [基础完整 kernel](../../flash-attn-v3/fa3_tma_wgmma_attention.cu) | Br64/Bc128/D128，FP16/FP8；FP8 Vt 与概率转换 |
| Intra-WG overlap | [D64 overlap](../../flash-attn-v3/fa3_intra_overlap_attention.cu) | 双 P slot、QK(n) 与 PV(n−1) 各提交一组，SASS 实际保留 wait_group 1；SS PV |
| Warp specialization | [WS](../../flash-attn-v3/fa3_ws_attention.cu) | producer 40 regs、consumer 232/248 regs，独立 K/V full-empty，FP8 producer 转置或 V col-major TMA |
| Inter-WG ping-pong | [WS](../../flash-attn-v3/fa3_ws_attention.cu) | 两 consumer WG 通过 256-lane named barriers 交替 QK/PV；同 kernel 独立 WG 路径作 A/B |
| Persistent / varlen / mask | [WS](../../flash-attn-v3/fa3_ws_attention.cu) | 静态 grid-stride、compact prefix + atomic task、ragged tail、causal/local/softcap |
| KV cache / Split-KV | [WS](../../flash-attn-v3/fa3_ws_attention.cu) | aligned page TMA、page1 cp.async gather、multi-query split combine、append KV 独立写 cache、small-M 直接 grid |
| Cluster multicast / epilogue | [Cluster](../../flash-attn-v3/fa3_cluster_attention.cu) | 2 CTA 共享 K/V 的 TMA multicast、SS/RS PV、SW128 O staging 与 TMA store |

[流水线图](../../flash-attn-v3/figure/fa3_strategy_pipelines.svg) 对应以上三个新增课程。

源代码对应关系（固定 SGLang commit fc8cbad6，vLLM 同类路径见 [工业源码调查](../../surveys/industrial/README.md)）：

- [tile_size.h](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/tile_size.h#L9) 选择 Br/Bc、RS/SS 和 IntraWGOverlap；[mainloop](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L1125) 执行 QK/PV 重叠。
- [CTA producer/consumer](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/flash_fwd_kernel_sm90.h#L308) 及 [warp scheduler](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L917) 使用寄存器重分配和 named barriers。
- [launch dispatch](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/flash_fwd_launch_template.h#L63)、[paged KV](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/paged_kv.h#L135) 和 [cluster 开关](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/flash_fwd_launch_template.h#L212) 对应调度/缓存/cluster 的分派。
- [TMA epilogue](https://github.com/sgl-project/sgl-flash-attn/blob/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper/epilogue_fwd.hpp#L37) 根据 Varlen/Split/PackGQA 选择 TMA O；cluster 课程复现固定 dense 的 store。

课程以代表性的 D64/D128 和一到两个 consumer WG 验证机制。上游其他 head dim/不等长 Dv、GQA/MQA 专用分组、论文的 FP8 block quantization / incoherent processing、训练及 MLA 仍是独立专题。AppendKV 在手写路径由独立的向量化写缓存 kernel 完成，源码使用融合 append pipeline。

## 2. 测试与性能

2026-12-23，H20-3e（78 SM），CUDA 12.8.93，sm_90a。对齐同一 Q/K/V/O/LSE/partial 地址，CUDA Graph 20 次调用，9 轮交替 CUDA Event 中位数。均比较独立 FP32 全张量 O/LSE；append 额外核对整个 cache。真实 upstream kernel trace 在 JSON 中。

### Intra-WG overlap，D64 / FP16

| B,H,Sq,Sk,D | vLLM | SGLang | wait0 | wait1 |
| --- | ---: | ---: | ---: | ---: |
| 32,32,512,512,64 | 748.43 | 711.01 | 603.83 | 573.80 |

单位 µs。wait1 相比同 kernel 的 wait0 降低 5.0%，且快于两个上游。SASS 中 wait1 路径存在 WARPGROUP.DEPBAR.LE gsb0, 0x1，wait0 路径不存在。

### Warp specialization / KV 调度，D128

| 精度 | 策略 (B,H,Sq,Sk) | vLLM | SGLang | WS 独立 | WS ping-pong | Small-M |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | Full Prefill (9,16,256,512) | 105.52 | 84.01 | 98.67 | 95.43 | — |
| FP16 | Varlen Causal (4,6,257,384) | 22.72 | 22.24 | 29.15 | 27.75 | — |
| FP16 | Paged TMA split4 (2,16,4,1024) | 20.08 | 28.26 | 21.73 | 21.60 | — |
| FP16 | Page1 gather split4 (4,16,1,4096) | 99.21 | 161.09 | 236.21 | 236.05 | 284.40 |
| FP16 | Local (64,32) (4,6,113,203) | 18.25 | 17.96 | 15.74 | 15.75 | — |
| FP16 | Paged append4 split4 (2,8,4,1024) | 17.69 | 20.67 | 15.07 | 15.15 | — |
| FP16 | Paged softcap50 split4 (2,16,4,1024) | 20.62 | 28.41 | 24.89 | 24.84 | — |
| FP8 | Full Prefill (9,16,256,512) | 61.76 | 58.29 | 65.76 | 65.49 | — |
| FP8 | Varlen Causal (4,6,257,384) | 18.37 | 17.67 | 23.34 | 23.60 | — |
| FP8 | Paged TMA split4 (2,16,4,1024) | 20.41 | 22.55 | 17.31 | 17.24 | — |
| FP8 | Page1 gather split4 (4,16,1,4096) | 65.28 | 90.14 | 180.34 | 180.31 | 104.88 |
| FP8 | Local (64,32) (4,6,113,203) | 13.82 | 14.33 | 14.35 | 14.35 | — |
| FP8 | V col-major (9,16,128,192) | 16.28 | 13.46 | 26.89 | 27.83 | — |
| FP8 | Paged softcap50 split4 (2,16,4,1024) | 21.27 | 23.07 | 21.10 | 21.10 | — |

Varlen 表中 Sq/Sk 是 batch 最大长度，其余请求按 cu_seqlens 缩短。V col-major 的两份上游使用 [vcolmajor-compat](../../surveys/industrial/README.md) 可选 profile（禁用不兼容的 append/Qv 实例）；其他为完整源码 profile。

WS 的 FP16 Local/append 和 FP8 Paged TMA/softcap 达到或超过较快上游。Page1 gather 仍有明显差距：FP16 WS 236.05 µs 对最快 99.21 µs，FP8 Small-M 104.88 µs 对最快 65.28 µs。FP8 small-M 相对 WS 减少约 42% 延迟；FP16 small-M 在该 shape 上较慢。新增策略的功能已验证，性能差距仍需进一步优化。此前 [六组调优 shape](../handwritten/README.md) 的验证独立保留。

### Cluster / TMA store，D128 FP16

| B,H,Sq,Sk,D | vLLM | SGLang | Unicast RS | Unicast SS | Cluster RS | Cluster SS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9,16,256,512,128 | 105.53 | 84.00 | 96.87 | 104.74 | 103.66 | 112.60 |

Cluster RS/SS 在这个 shape 上较 unicast 慢，当前教学实现为 one-slot multicast 且每 tile cluster 同步，实际源码还结合 producer/consumer 与流水线。SASS 中 cluster 有 4 处 UTMALDG.4D.MULTICAST，所有变体有 2 处 UTMASTG.4D。GMMA 64-bit descriptor 的 start address 仅保留 14 bits，确保 rank1 的 cluster 地址不会写入 leading offset 字段。

## 3. 证据与复现

- [D64 Intra A/B](intra.json)、[WS / KV A/B](ws.json)、[Cluster A/B](cluster.json)。全部 16 组通过。
- [资源与 SASS 指令](resources.json)。三类新增 kernel 无 ptxas spill，WS 的 USETMAXREG 及 named barrier、gather LDGSTS 均有 SASS 记录。
- [独立 CPU double reference](standalone.json)。本地 CUDA 13.0.88 精确 sm_90a compile 和 H20 18 个测试配置通过。

```sh
python3 tools/h20.py --target sm_90a --id fa3.intra_overlap_attention --id fa3.ws_attention --id fa3.cluster_attention
python3 tools/industrial/h20.py strategies --reps 20
```

第二条命令复用已构建的 [工业 baseline stage](../industrial/README.md)，输出 raw JSON、compile/resource/SASS 到 codex-output/strategies/reproduction/。
