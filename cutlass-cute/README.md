# CUTLASS / CuTe 实现

本目录统一存放依赖 CUTLASS 或 CuTe 的正向 MHA 学习实现, 按 FA 版本和实际机制细分. 手写 CUDA / inline PTX 课程位于 basic/、flash-attn-v1/、flash-attn-v2/、flash-attn-v3/.

学习顺序: CuTe layout/tiled copy → FA2 SM80 MMA → FA3 SM90 TMA/WGMMA collective → Hopper 工业 kernel. 通过实际 logical/physical layout、thread slice、operand fragment 和 pipeline 说明代码. 基础 CuTe 先修直接衔接本机 cutlass-handbook.

上游源码范围和固定 commit 见 [源码调查](../surveys/README.md).

- [vLLM / SGLang 工业 Forward](industrial/README.md) - 两 fork 的真实 FA2/FA3 kernel 与调度特化.
- [FA3 WGMMA MHA](fa3/fa3_cute_attention.cu) - 与手写 FA3 对照, 使用 CuTe 的实际 K-major Layout、TiledMMA 和 fragment.

CUTLASS 头文件默认使用本机 cutlass-handbook/third-party/cutlass (commit 2e1c24eaf13927ff97cd991d1fbdd6bf242da36a), 可通过 --cutlass-path 或 CUTLASS_PATH 指定. H20 runner 同步头文件至临时目录.
