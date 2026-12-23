# FlashAttention Handbook 维护约定

优先使用 [.agents/skills/flash-attn-handbook-maintainer/SKILL.md](.agents/skills/flash-attn-handbook-maintainer/SKILL.md).

- 范围: FlashAttention V1/V2/V3 正向推理 MHA, 包括 dense/causal、Prefill/Decode、KV Cache、Split-KV、varlen、FP16/BF16/FP8. 反向传播、训练专用逻辑和 MLA 不纳入课程. 业界 GQA/MQA 专有分组实现也不纳入 MHA 主课程.
- 以独立可编译的 CUDA 源码为主, 使用聚焦当前数据流的中文注释. basic/ 只作导学, 不写数学长篇教程; 从已有 FA1/FA2 实现进入 Hopper. 基础 CUDA/PTX 和 CuTe 先修引用对应 Handbook.
- 变量就近声明, 最小化作用域. 任何显式数据搬运先计算每线程元素数和读/写矩阵坐标, 再计算地址. 参照 [CUDA 代码规范](CUDA_STYLE.md). CUTLASS/CuTe 实现统一放在 cutlass-cute/.
- 基本完整实现以 SVG 画清 GMem → SMem → Reg → MMA → Reg/SMem → GMem, 图与代码变量、实际架构、线程映射一致. 优先复用 [FA2 图例模板](flash-attn-v2/figure/README.md).
- 已有源码是学习者的实际笔记, 保留算法、性能、注释知识和 SVG. 阅读上游前先按本规范重写/整理中文注释和布局索引, 记录固定 commit、路径/行号、许可证及修改. 风格调整前后核对实际编译、独立参考、SASS/资源用量及必要的 A/B CUDA Event. 不假定编译器输出必然一致.
- 工业源码中各 fork 的完整 Forward 实例与依赖放在 cutlass-cute/industrial/, 由 surveys/industrial/ 的源码、shape/dtype 与 dispatch 清单登记. 性能比较必须使用真实上游实例, 记录 package 与可选编译配置的差异以及实际 kernel trace.
- curriculum.json 是稳定 ID、路径、架构、先修、学习状态的来源. 新代码 learned=false; 已学习代码的风格整理保留状态. 新增实际学习内容时重置对应状态. 执行 python3 tools/handbook.py index/check/progress, 学习目录统一生成.
- 正确性用 CPU 或独立数学参考检查, CUDA API 检查返回值. SM80 编译和 H20 SM90 兼容实测分别记录, Hopper WGMMA 使用 sm_90a. 性能实验仅在空闲 H20 上执行; 原始报告、上游 checkout、编译产物和临时脚本在 codex-output/, 可持久化的课程结果在 results/.
- PR 仅在用户明确要求时创建, 合并由用户决定.
