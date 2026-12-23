# Hopper FA3 手写 CUDA 实测

2026-12-23，空闲 NVIDIA H20-3e (78 SM)，CUDA 12.8.93，`sm_90a`。手写实现 [fa3_tma_wgmma_attention.cu](../../flash-attn-v3/fa3_tma_wgmma_attention.cu)。

## 1. 代表性 shape

所有 shape 来自两份上游的测试/基准，MHA (`Hq=Hkv=16, D=128`)，连续 BSHD，输入 Q/K/V 为相同 dtype。FP8 为 E4M3，输出 BF16；FP16 输出 FP16。

| 类型 | B | Sq | Sk | 策略 |
| --- | ---: | ---: | ---: | --- |
| Causal Prefill | 9 | 64 | 128 | 单 Q tile，bottom-right causal mask |
| Full Prefill | 9 | 256 | 512 | 4 个 Q tile，每 CTA 4 轮 online softmax，K/V 流水线 |
| Split-KV Decode | 4 | 1 | 4096 | 4 splits，每 split 8 个 KV tile；第二个 kernel 合并 O/LSE |

手写 CTA 固定 Br64/Bc128、128 线程；FP16 Full Prefill 使用 K 双缓冲、V 单缓冲和合并写回。FP8 的 QK/PV 使用 k32 WGMMA，V 转置后使用 K-major，P 转 E4M3 前乘 256 并在归一化中约去。FP16 QK/PV 使用 k16 WGMMA，V 保留 MN-major。

## 2. A/B 性能

单位 µs，40 次调用/Graph，9 轮交替执行中位数。同一 Q/K/V/O/LSE/workspace 地址，包含完整 GPU forward 路径及 Decode combine。

| dtype | shape | vLLM FA3 | SGLang FA3 | 手写 CUDA | 相对最快上游 |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 | Causal Prefill | 15.34 | 17.85 | 11.21 | −26.9% |
| FP16 | Full Prefill | 105.43 | 83.98 | 87.13 | +3.8% |
| FP16 | Split-KV Decode | 94.35 | 159.66 | 91.63 | −2.9% |
| FP8 | Causal Prefill | 17.03 | 18.26 | 7.57 | −55.5% |
| FP8 | Full Prefill | 61.50 | 58.02 | 53.60 | −7.6% |
| FP8 | Split-KV Decode | 63.97 | 94.96 | 46.31 | −27.6% |

两次独立 A/B 均为五组快于最快上游，一组慢 3.8%。比较范围为固定 MHA shape 的 GPU forward 延迟。实际 trace 中上游 causal Prefill 含 scheduler memset，Split-KV 含 varlen prepare 与 combine。手写固定 shape 直接 grid 调度；不能将全部差异归因于 WGMMA 主体。

上游源来自已验证的 [工业源码清单](../../surveys/industrial/source_inventory.json)，用 full-source 构建配置和真实实例：
- [vLLM](https://github.com/vllm-project/flash-attention/tree/b995998b455d2490e7864671af5bec495d6f9739/hopper)，commit `b995998b455d2490e7864671af5bec495d6f9739`
- [SGLang](https://github.com/sgl-project/sgl-flash-attn/tree/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a/hopper)，commit `fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a`

## 3. 正确性与资源

六组对全部 O 和 LSE 与独立 FP32 attention 比较，均通过。RMSE 与 max abs 按两份上游误差量级校验，FP8 允许 P 量化、tile 顺序和 Tensor Core 的舍入差异。本地 CUDA 13.0.88 精确 sm_90a 编译通过；H20 独立可执行程序另用 CPU double attention 验证两种精度的六个负载，FP8 使用非单位 per-head descale。

| dtype | Causal / Full / Decode 寄存器每线程 | 三条路径动态 SMem |
| --- | --- | --- |
| FP16 | 171 / 156 / 169 | 144 / 112 / 144 KiB |
| FP8 | 238 / 234 / 234 | 88 / 88 / 88 KiB |

ptxas 无 stack/spill；另有 1 KiB 静态 SMem，对应 cuobjdump 报告含保留空间的 2 KiB。SASS 确认 HGMMA（FP16）、QGMMA（FP8）、UTMALDG 等指令。

- [实测原始数据与 profiler kernel 名称](fa3_h20.json)
- [SASS 静态指令与资源](fa3_resources.json)
- [独立编译和 CPU reference](standalone.json)

## 4. 复现

只运行独立 CUDA 正确性检查：
```sh
python3 tools/h20.py --target sm_90a --id fa3.tma_wgmma_attention
```

在已有工业 H20 stage 和对应 baseline libraries 上运行 A/B：
```sh
python3 tools/industrial/h20.py handwritten
```

复现产物放入 `codex-output/handwritten/reproduction/`。上游 baseline 构建流程见 [工业实验](../industrial/README.md)。当前实现支持 D=128、连续 BSHD、Sk 为 128 的倍数、Sq ≤ Sk，显式 split 仅支持单 Q Decode。
