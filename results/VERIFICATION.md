# 验证记录

2026-12-22. 本地 CUDA 13.0.88; H20-3e 容器 CUDA 12.8.93. 保持 assert 启用.

## 编译及正确性

- 14/14 独立 .cu 通过精确 target 编译: 12 个 sm_80、2 个 sm_90a.
- 14/14 在 H20 上完成参考验证, 共 28 次程序运行. 7 个旧实现各验证 D=64/128、stage=1/2, 另外验证最小合法 N, 共 42 个 stage 配置; N=256 使用所有 Q 行的 CPU 参考.
- 基础导学覆盖两 batch/两头、稳定 softmax、分块尾部和 causal mask. 两个 Hopper 实现使用相同固定 dense MHA 输入, CPU double 参考.
- SM80 实验在 H20 使用 sm_90 兼容重编译; 对应真实 SM80 硬件的实跑尚未进行.

## 原有 FA1/FA2 代码维护

原始 7 个文件中 2 个通过本地编译; 4 个 FA2 文件的 cp.async 地址表达式因 sizeof 得到 64-bit, 与 PTX r 约束不匹配. fa2_split_q_kv 还存在 FP16 分支的 w 未声明. 修复为显式 uint32_t 地址与 w=tile_V_Bc*2; 保留原始副本和编译报错.

统一 GMem/SMem 行列坐标、每线程元素数、写回指针和作用域就近声明. A/B 的 before 是仅修复上述编译错误的可编译版本, after 与最终相关计算的 sm_80 .text 完全相同.

| 课程 | .text 完全相同实例 / 全部实例 |
| --- | ---: |
| fa1.split_kv | 0/4 |
| fa2.split_q_kv | 0/4 |
| fa2.share_kv | 4/4 |
| fa2.share_qkv | 4/4 |
| fa2.share_qkv_prefetch | 4/4 |
| fa2.tiling_qk | 4/4 |
| fa2.tiling_qkv | 4/4 |

上述比较使用 CUDA 13.0.88 的 sm_80 cubin, 另对有差异的两个 kernel 用 H20 CUDA 12.8.93 编译为 sm_90 交替测量 A/B. 每侧 4 次独立程序, 每次取 5 轮 CUDA Event(每轮 20 次 kernel) 中位数, 表中再取 4 次中位数. 同输入 hash、相同寄存器数和 shared memory.

| Kernel | N | D | Stage | Before (us) | After (us) | 时间变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fa1_split_kv | 1024 | 64 | 1 | 155.592 | 155.287 | -0.20% |
| fa1_split_kv | 1024 | 64 | 2 | 157.186 | 156.848 | -0.21% |
| fa1_split_kv | 2048 | 128 | 1 | 1156.960 | 1156.701 | -0.02% |
| fa1_split_kv | 2048 | 128 | 2 | 1234.986 | 1234.982 | -0.00% |
| fa2_split_q_kv | 1024 | 64 | 1 | 144.530 | 144.446 | -0.06% |
| fa2_split_q_kv | 1024 | 64 | 2 | 137.713 | 137.652 | -0.04% |
| fa2_split_q_kv | 2048 | 128 | 1 | 1243.693 | 1243.701 | +0.00% |
| fa2_split_q_kv | 2048 | 128 | 2 | 1257.615 | 1258.285 | +0.05% |

这 8 个测试配置均正确且资源一致, 观察到的耗时变化范围为 -0.21% 至 +0.05%. 性能结论限于该测试负载.

## 资料检查

- 10 张用户原始 SVG 原样保留; 新 FA3 SVG 已解析及渲染核对, 生成器覆盖 128×8 个输出寄存器坐标且无重复.
- 四个上游源码版本及 91 个精选源文件的 blob、行数核对通过.
- tools/handbook.py check 验证 14 个稳定 ID、路径、学习顺序、索引和学习状态.

源文件 SHA-256、编译目标、各次运行状态及 A/B 结果见 [verification.json](verification.json). 原始日志位于 codex-output/verification/.

## 2026-12-23 FA3 FP16 / FP8

新增 1 个 sm_90a 独立 CUDA 课程，H20 编译及 CPU double reference 六个负载全部通过。真实 vLLM / SGLang FA3 固定 shape A/B 结果、资源和复现命令见 [手写 FA3 实测](handwritten/README.md)。

## FA3 常见策略扩展

三个新课程的本地 sm_90a 编译与 H20 CPU double reference 共 18 个配置通过。16 组策略 A/B 实测（15 个不同 shape/dtype）和实际 SASS 证据见 [FA3 策略验证](strategies/README.md)。
