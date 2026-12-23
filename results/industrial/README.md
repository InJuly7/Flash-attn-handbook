# 工业 Forward Kernel A/B 验证

H20-3e, CUDA 12.8.93. FA2 sm_90 兼容编译, FA3 sm_90a release. 原版与改写版用相同源码依赖、输入、adapter 和编译参数. 完整验证矩阵耗时较长, 以下文件由 `tools/industrial/h20.py collect` 更新.

2026-12-22 实测矩阵完成. 582/582 对 library 编译通过, 984/984 条 H20 case 输出逐位一致且 kernel trace 一致. 耗时变化范围为 -2.97% 至 +2.88%, 中位数 -0.004%. 286/286 对原生 SM80/SM100a 对象编译通过, 仅进行了机器码与资源用量核对.

- [summary.json](summary.json) 实际完成数、正确性、机器码和性能差异汇总.
- [performance.csv](performance.csv) 每一条测试的 shape、dtype、实际实例、CUDA Event 时间及误差; `pending` 表示尚未完成.
- [coverage.csv](coverage.csv) 来源清单逐文件状态, aggregate 的 `compiled` 为具体实例均完成编译; `other_architecture` 对应 FA3 非 Hopper 实例.
- [sass.csv](sass.csv) cuobjdump 对 H20 兼容 / Hopper 设备函数的 SASS 与资源占用对比.
- [native_sass.csv](native_sass.csv) 原生 SM80 / SM100a 编译对象的 SASS 与资源占用对比.
- [kernel_traces.json](kernel_traces.json) 两侧实际 profiler kernel 名.

验证配置与复现命令见 [工业调度清单](../../surveys/industrial/README.md). 此表记录源级 forward library A/B, H20 上不能测量 SM80/SM100 的原生架构性能.

对于 PyTorch profiler 缺失的长序列 trace, 使用 NCU 只捕获实际 forward launch 的 kernel 名称; CUDA Event 计时结果保持原记录. `append_kv` case 还逐元素核对两侧写回的完整物理 K/V cache, 含随机页表.

SGLang FA2 D32/64/96/128 的非 causal Split-KV 完整编译配置在 H20 上均复现原版非法地址访问. [full_profile_failures.json](full_profile_failures.json) 和 [独立原版 probe](full_profile_probe_failures.json) 保留失败证据, [profile_exceptions.json](../../surveys/industrial/profile_exceptions.json) 记录这些实际 aligned MHA 输入的兼容编译配置. `performance.csv` 的 24 条 `selected-mha` 记录使用相同配置的原版与改写版 A/B, 完整源文件保持原样.

SM80 原生 `vllm/flash_fwd_split_align_hdim128_bf16_causal_sm80.cu` 的部分函数出现等价 predicate 计算与寄存器分配顺序变化 (例如 `ISETP.GE`/`ISETP.LT` 的条件组合), 寄存器与 SMem 资源相同. 对应 H20 兼容运行结果通过 performance.csv 核查. 原生 SM80 性能需要对应架构硬件.

H20 实跑的 SGLang FA2 `hdim128` BF16/FP16 causal Split-KV 有部分 SASS 变化, 资源占用保持一致; 已测 4 次单/多 split 路径输出逐位相同, 耗时变化 -0.08% 到 +0.70%. 详见 performance.csv 与 sass.csv. 原生 SM80 的 vLLM D=32 split-align 部分函数寄存器数也发生变化, 例如 167→164、192→194、200→206, 不能据此推断 SM80 实机性能.

[远端源码 hash 核对](source_hash_check.json) 已确认用于编译的原版和改写版源码共 2052 个文件全部与清单匹配. [编译参数核对](compiler_flags_check.json) 比较原版与改写版实际编译/链接命令的开关. [资源差异明细](resource_deltas.json) 记录发生变化的每个函数的寄存器和资源占用.
