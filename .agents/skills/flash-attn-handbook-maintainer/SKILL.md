---
name: flash-attn-handbook-maintainer
description: 维护正向 MHA FlashAttention V1/V2/V3 独立 CUDA/CuTe 实验、Hopper 源码学习、线程布局 SVG、学习进度和实测记录.
---

1. 读取 AGENTS.md、CUDA_STYLE.md、curriculum.json 和相关 kernel. 以实际 QK、Softmax、PV、流水线、调度、写回机制安排课程; basic 只作简短代码导学. 范围为正向推理 MHA. 后续学习需要相应硬件原语时链接已有 Handbook.
2. 每个新实验自带输入和独立参考验证. 局部变量就近声明; 显式搬运按每线程 elems、ld/st_gmem/smem_q/k/v/p/s/o_r/c、地址、指令的顺序书写. PTX 保留操作数与同步语义, 采用 LeetCUDA 宏. CUTLASS/CuTe 的实现仅放 cutlass-cute/.
3. 基本实现画 SVG. 复用 flash-attn-v2/figure/README.md 的四类原图设计, 从实际 kernel 参数、线程映射、寄存器 fragment、slot 和字节数计算, 渲染核对. 复杂机制可单独画流程/异步时间线.
4. 读取业界源码先固定 commit, 查阅许可证, 按本项目规范整理后学习. 记录路径/行号和机制, 保留原始副本; 相同机制跨 fork 去重. 用同一形状和精度验证, 核对 SASS/寄存器/SMem; 若机器码改变则记录 A/B 实测和分析. 证据放 codex-output/, 持久化结论放 results/.
5. curriculum.json 维护稳定 ID、先修、target、learned 和运行形状; 用 tools/handbook.py index/check/progress 维护导览. tools/run.py 编译, tools/h20.py 在空闲 H20 验证, 分开记录原架构编译与兼容实跑.
