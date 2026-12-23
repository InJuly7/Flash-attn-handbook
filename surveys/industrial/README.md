# FA2 / FA3 工业实现调度清单

| fork | FlashAttention commit | CUTLASS commit |
| --- | --- | --- |
| vLLM | [b995998b](https://github.com/vllm-project/flash-attention/tree/b995998b455d2490e7864671af5bec495d6f9739) | `62750a2b75c802660e4894434dc55e839f322277` |
| SGLang | [fc8cbad6](https://github.com/sgl-project/sgl-flash-attn/tree/fc8cbad6b6b90220cf6ef8121c29e299a3ba7d9a) | `7127592069c2fe01b041e174ba4345ef9b279671` |

## 清单

| 文件 | 含义 |
| --- | --- |
| [shape_cases.json](shape_cases.json) | 540 组 workload, 含上游 benchmark 的 24 组完整形状组合以及实际测试参数域中的边界和推理场景 |
| [dispatch_cases.json](dispatch_cases.json) | 984 条 workload/fork/FA 版本与实际 `.cu` 实例的映射, 582 个 A/B 库对 |
| [dispatch_inventory.json](dispatch_inventory.json) | 926 个显式编译文件, 校验原版与改写版的模板参数及 aggregate include |
| [source_inventory.json](source_inventory.json) | 1026 个实际前向文件及两侧 SHA-256 |
| [host_dispatch_equivalence.json](host_dispatch_equivalence.json) | 编译真实 host dispatcher 与 static switch, 核对计划中的每条实例选择 |
| [tile_equivalence.json](tile_equivalence.json) | 3936 种 FA3 `tile_size_fwd_sm90` / `tile_size_fwd_sm8x` 输入组合, 原版与改写版结果完全一致 |

FA2 常规路径先按 dtype、causal 和向上补齐的 head dim (32/64/96/128/192/256) 选择显式实例; KV cache 进入 Split-KV dispatcher. vLLM 还有单 split 对齐路径和 block/token sparse 路径. FA3 根据 architecture、QK/V head dim、dtype、non-TMA paging、split、softcap、PackGQA 选择实例, launch template 内部按实际序列长度、mask、layout 等继续选择 tile、cluster、mainloop 和调度器.

两 fork 每个各有 220 个具体 SM90 `.cu` 实例和 60 个 aggregate `.cu` (include 具体实例). 全部具体 SM90 实例已加入测试计划; 其他架构实例也已登记并整理源码. MHA 测试使用 Hq=Hkv, 可选 PackGQA 强制特化与 split/paged 共享的 PackGQA 路径都纳入. 额外 Qv/MLA 不在 MHA 学习范围.

## 从 shape 定位 kernel

两个上游 benchmark 的 24 组基础测试取 `(B, N) = (32, 512), (16, 1024), (8, 2048), (4, 4096), (2, 8192), (1, 16384)`, 每组分别测 `D=64/128`, `H=2048/D`, FP16, causal 开/关. 其余 case 取自上游 test 参数域及显式实例覆盖需求.

| 示例输入 | 调度差异 |
| --- | --- |
| FA2 BF16, D=111, causal | 补齐到 D=112, 进入 `flash_fwd_hdim128_bf16_causal_sm80.cu` |
| FA3 E4M3, D=64, causal, Q>64, dense | vLLM `BLOCK_M/N=192/128`, SGLang `192/160`, PV 均用 RS WGMMA |
| FA3 BF16, D=128, Q=4, K=1024, causal, page=128, splits=4 | `flash_fwd_hdim128_bf16_paged_split_sm90.cu`; vLLM 单 MMA warpgroup tile `64/128`, SGLang `128/128` |

上述 tile 值由两 fork 实际 `tile_size_fwd_sm90` 函数计算. 完整输入输出表见 [vLLM](vllm_tile_choices.csv) 和 [SGLang](sglang_tile_choices.csv); `mask=0/1/2` 分别为 full/causal/local.

## 验证方法

- 固定源码与 CUTLASS, 原版和改写版分别编译真实 `.cu` 与 shared headers, 两侧共用相同 host adapter 和编译开关. H20 上 FA2 `sm_90` 兼容编译, FA3 `sm_90a` release (`-DNDEBUG`, GDC). SM80、SM100 对应 native cubin 另作 SASS 比较.
- Adapter 直接调用 `run_mha_fwd_` / Split-KV / sparse 实例, 保留模板内部的实际 kernel dispatch; 以显式 split 数和 PackGQA 设置覆盖不同特化. 完整源码编译配置包含 vLLM wheel 的 `VARLEN_ONLY`/`PACKGQA_ONLY` 裁剪之外的路径. 另以 CMake 的实际 package 开关验证 27 组 vLLM 变长、缓存推理场景. FP8 V column-major 使用上游可选 `FLASHATTENTION_ENABLE_VCOLMAJOR` 编译配置. 固定快照默认关闭该配置; 直接打开时两个 fork 会实例化不兼容的 append/Qv stride. [vcolmajor_compat.py](../../tools/industrial/vcolmajor_compat.py) 在隔离副本应用相同兼容修改, 禁用 AppendKV, 用于此可选配置的 A/B. H20 的 PyTorch 2.8 通过 [host 检查兼容头](../../tools/industrial/compat/torch/headeronly/util/Exception.h) 编译 vLLM 新稳定 API 头依赖.
- 独立 FP32 reference 检查抽样 Q 行和 heads, 两侧 O 全量对比. CUDA Graph + CUDA Event 交替 ABBA, 每侧 14 轮、每轮 20 次 launch, 比较中位数. Profiler 记录实际 kernel 名; `cuobjdump` 对比整个实例对象内函数的 SASS 与资源占用.
- SGLang FA2 非 causal Split-KV 同时实例化普通与 local mask, PTX 文件很大. 此类 `.cu` 两侧均使用 `--split-compile=8` 和 ptxas 对应并行编译开关, 保留完整模板分支. 对少量短 kernel 的计时波动加长 CUDA Graph 的测量窗口复测.
- [profile_exceptions.json](profile_exceptions.json) 记录完整配置原版在 H20 出现非法地址的实例. 对应 aligned MHA case 使用上游已有的 `DISABLE_LOCAL/ALIBI/SOFTCAP/UNEVEN_K` 开关, 选择实际相同的 forward 模板, 两侧共同采用 `selected-mha` 配置. 完整源码与对象审计保留, 运行失败见 results/industrial/full_profile_failures.json.

从 [已改写源码](../../cutlass-cute/industrial/README.md) 学习, 用 [覆盖与实测记录](../../results/industrial/README.md) 判断具体实例的验证进度.

## 复现

先将两个固定 commit 的 checkout 放在 `codex-output/upstream/{vllm-flash-attention,sgl-flash-attn}` 并取得对应 CUTLASS git commit. 两侧的源码内容可用 `python3 tools/industrial/import_sources.py --check` 验证.

```sh
python3 tools/industrial/collect_cases.py
python3 tools/industrial/dispatch_cases.py
python3 tools/industrial/inventory_dispatch.py
python3 tools/industrial/verify_dispatch.py
python3 tools/industrial/tile_table.py
python3 tools/industrial/reproduce_sources.py
python3 tools/handbook.py check
```

`reproduce_sources.py` 使用 clang-format 19.1.7 在临时目录重放源码转换, 并逐文件核对 hash. 已对 1026 个文件通过精确复现.

在 H20 空闲时启动, 编译结果会持续保存在远端 workspace, 可边编译边测.

```sh
python3 tools/industrial/h20.py stage
python3 tools/industrial/h20.py start --jobs 8 --native-jobs 4
python3 tools/industrial/h20.py status
python3 tools/industrial/h20.py collect
```
