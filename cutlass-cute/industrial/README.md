# vLLM / SGLang 工业级 Forward Kernel

这里保留两个固定 fork 的真实 FA2 SM80 与 FA3 SM90/CuTe 前向实现, 包括 launch template、显式实例、mainloop、调度、KV cache、softmax 和 epilogue. 先结合具体 shape 阅读实际选中的模板, 再进入 kernel.

| | vLLM | SGLang |
| --- | --- | --- |
| FA2 launch | [flash_fwd_launch_template.h](vllm/csrc/flash_attn/src/flash_fwd_launch_template.h) | [flash_fwd_launch_template.h](sglang/csrc/flash_attn/src/flash_fwd_launch_template.h) |
| FA2 kernel | [flash_fwd_kernel.h](vllm/csrc/flash_attn/src/flash_fwd_kernel.h) | [flash_fwd_kernel.h](sglang/csrc/flash_attn/src/flash_fwd_kernel.h) |
| FA3 launch | [flash_fwd_launch_template.h](vllm/hopper/flash_fwd_launch_template.h) | [flash_fwd_launch_template.h](sglang/hopper/flash_fwd_launch_template.h) |
| FA3 warp specialization | [flash_fwd_kernel_sm90.h](vllm/hopper/flash_fwd_kernel_sm90.h) | [flash_fwd_kernel_sm90.h](sglang/hopper/flash_fwd_kernel_sm90.h) |
| FA3 TMA/WGMMA mainloop | [mainloop_fwd_sm90_tma_gmma_ws.hpp](vllm/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp) | [mainloop_fwd_sm90_tma_gmma_ws.hpp](sglang/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp) |

## 推荐阅读路径

1. FA2 `kernel_traits.h` → `flash_fwd_launch_template.h` → `flash_fwd_kernel.h` → `utils.h`. 对照实际 GMem/SMem copy partition、LDMATRIX、MMA、尾块及 Split-KV.
2. FA3 `flash_api.cpp` → `tile_size.h` → `flash_fwd_launch_template.h` → `instantiations/`. 查找 dtype、QK/V 维度、mask、分页、PackGQA、Split 的模板参数.
3. FA3 `flash_fwd_kernel_sm90.h` → `mainloop_fwd_sm90_tma_gmma_ws.hpp` → `softmax.h` → `epilogue_fwd.hpp`. 关注 producer/consumer、mbarrier、SMem slot、QK/PV WGMMA 和 O/LSE 写回.
4. 实际长序列和 KV cache 路径读 `paged_kv.h`、`flash_prepare_scheduler.cu`、`tile_scheduler.hpp`、`flash_fwd_combine_kernel.h`.

## CuTe 代码规范对照

- `gmem_q_tile` / `smem_q_tile` 是 tile tensor, `ld_gmem_q` / `st_smem_q` 是 TiledCopy 的单线程 partition. Identity tensor partition 提供逻辑 `_r/_c` 坐标, 实际地址由 layout/swizzle 给出.
- `elems_r`、`elems_c` 说明当前线程的 copy atom 个数, `size<0>` 对应每个 atom 的元素. TMA 指令由 producer 提交整个 tile.
- `R_Q/R_K/R_S/R_P/R_V/R_O` 对照实际 MMA fragment 和 accumulator; 保留模板、指令与流水线语义.

上游来源、测试形状、调度覆盖和复现入口见 [工业源码调查](../../surveys/industrial/README.md), A/B 状态见 [实测结果](../../results/industrial/README.md). 每个 fork 保留自己的上游许可证.

## 对照实际 thread layout

**FA2 D128 FP16/BF16 dense (H20)**

从 `run_mha_fwd_hdim128` 进入 `Flash_fwd_kernel_traits<128,128,64,4,false,false,T>`. `Br=128`, `Bc=64`, `128 threads`. GMem 每条 copy atom 为 16 bytes/8 元素, `GmemLayoutAtom=(16,8)`, `ValLayout=(1,8)`.

| 向量化逻辑坐标 | Q | K/V |
| --- | --- | --- |
| 每线程 row atom 数 `elems_r` | 8 | 4 |
| 每线程 column atom 数 `elems_c` | 2 | 2 |
| 每线程搬运元素 | 128 | 64 |

以 Q tile 为例, `i∈[0,8)`, `j∈[0,2)`, `e∈[0,8)`:

```cpp
const int ld_gmem_q_r = m_block * 128 + tid / 8 + i * 16;
const int ld_gmem_q_c = (tid % 8) * 8 + j * 64 + e;
const int st_smem_q_r = tid / 8 + i * 16;
const int st_smem_q_c = ld_gmem_q_c;
```

实际 SMem 地址由 `SmemLayoutAtomQ=Swizzle<3,3,3> ∘ Layout<(8,64),(64,1)>` 和 `tile_to_shape` 映射. 原源码刻意选择 `kGmemThreadsPerRow=8`, 让 D128 两个 64-column swizzle tile 分两次搬运, 减少同一组 bank 的写入冲突. Q SMem 32 KiB, K/V 各 16 KiB. 参照 [真实 traits](vllm/csrc/flash_attn/src/kernel_traits.h) 与 [copy helper](vllm/csrc/flash_attn/src/utils.h).

**FA3 D128 BF16 paged decode, Q=4, page=128, split=4**

vLLM `use_one_mma_wg` 选择 `BlockM=64, BlockN=128`; SGLang 为 `BlockM=128, BlockN=128`. 两侧均为 `kStages=2`, `PackGQA=true`, `PagedKVNonTMA=true`. 前者 1 个 producer WG + 1 个 consumer WG (256 threads), 后者 1 个 producer WG + 2 个 consumer WG (384 threads). Non-TMA PagedKVManager 按 page table 得到物理 token 地址, producer 以 cp.async 填充 K/V 双缓冲, consumer 通过 WGMMA QK/PV 与在线 softmax 更新 accumulator, 最后 combine kernel 归并各 split 的 O/LSE.

对照 [vLLM launch](vllm/hopper/flash_fwd_launch_template.h)、[SGLang launch](sglang/hopper/flash_fwd_launch_template.h)、[PagedKVManager](vllm/hopper/paged_kv.h) 和 [实际 tile 清单](../../surveys/industrial/README.md).
