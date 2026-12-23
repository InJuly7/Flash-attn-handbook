# FlashAttention Handbook

以独立 CUDA kernel 学习 FlashAttention V1、V2、V3 的正向推理 MHA 和 Hopper 业界实现. 代码优先, 少量中文注释和独立正确性检查.

## 学习入口

- [基础导学](basic/README.md) - 5 个小实验.
- [FA1](flash-attn-v1/README.md) 和 [FA2](flash-attn-v2/README.md) - 用户已有的实现与逐线程 SVG.
- [FA3](flash-attn-v3/README.md) - Hopper WGMMA/TMA、异步流水线和完整 MHA；[FP16 / FP8 手写 CUDA 实测](results/handwritten/README.md)、[常见 FA3 策略覆盖](results/strategies/README.md).
- [CUTLASS / CuTe](cutlass-cute/README.md) - 专用实现目录.
- [业界源码调查](surveys/README.md) - Dao-AILab、vLLM、SGLang、Tencent.
- [vLLM / SGLang 工业 Forward 实现](cutlass-cute/industrial/README.md) - 真实 FA2/FA3 源码、shape/dtype 调度与 A/B 验证.

从 [学习顺序](LEARNING_ORDER.md) 进入, 用 [学习进度](LEARNING.md) 标记课程. [维护约定](AGENTS.md) 与 [CUDA 代码规范](CUDA_STYLE.md) 继承用户的 Handbook 学习习惯.

课程聚焦正向 MHA, 包括 Prefill、Decode、causal、KV Cache、Split-KV、变长序列与低精度. 先修参考本机 cuda-handbook 的 LEARNING_TEMP.md、kernel-opt-handbook 的 A/B 优化实验和 cutlass-handbook 的 CuTe 课程. SVG 规范见 [原图模板](flash-attn-v2/figure/README.md).

## 使用

```sh
python3 tools/handbook.py index
python3 tools/handbook.py check
python3 tools/handbook.py progress
python3 tools/run.py --id basic.tiled_attention
python3 tools/h20.py --id basic.tiled_attention
```

编译单文件:

```sh
mkdir -p codex-output/manual
nvcc -std=c++17 -O3 -UNDEBUG -arch=sm_80 basic/tiled_attention.cu -o codex-output/manual/tiled_attention
codex-output/manual/tiled_attention
```

FA1/FA2 已有 demo 支持参数 `B H N D [device=0] [stage=0:both,1,2] [seed=1]`. 各文件对 N 的整块约束见程序入口. WGMMA 使用 `sm_90a`. 原始日志与编译产物放在 codex-output/, 课程验证见 [results/VERIFICATION.md](results/VERIFICATION.md).
