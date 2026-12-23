# 学习顺序

先完成代码中的先修知识, 再进入相应版本.

1. [Naive MHA](basic/naive_attention.cu) - `sm_80`
   - QK、Softmax、PV 分为三个 kernel; S/P 写入 GMem
2. [Stable Softmax](basic/stable_softmax.cu) - `sm_80`
   - 先求最大值再归一化
   - 先修 [Naive MHA](basic/naive_attention.cu)
3. [Online Softmax](basic/online_softmax.cu) - `sm_80`
   - 按 tile 更新 m/l, 第二遍生成 P
   - 先修 [Stable Softmax](basic/stable_softmax.cu)
4. [Online Softmax + PV](basic/online_softmax_weighted_sum.cu) - `sm_80`
   - 同时重缩放分母及 O 向量, 无需保存 P
   - 先修 [Online Softmax](basic/online_softmax.cu)
5. [Tiled MHA](basic/tiled_attention.cu) - `sm_80`
   - Q tile 固定, K/V tile 滚动; 非整块序列及 causal mask
   - 先修 [Online Softmax + PV](basic/online_softmax_weighted_sum.cu)
6. [FA1 Split-KV](flash-attn-v1/fa1_split_kv.cu) - `sm_80`
   - warp 间分割 K/V; 跨 warp softmax 归约、P 写入 SMem
   - 先修 [Tiled MHA](basic/tiled_attention.cu)
7. [FA2 Split-Q / 共享 K/V](flash-attn-v2/fa2_split_q_kv.cu) - `sm_80`
   - warp 负责独立 Q 行; P 保存在寄存器; padding / swizzle
   - 先修 [FA1 Split-KV](flash-attn-v1/fa1_split_kv.cu)
8. [FA2 K/V 共享存储](flash-attn-v2/fa2_share_kv.cu) - `sm_80`
   - K/V 共享内存复用
   - 先修 [FA2 Split-Q / 共享 K/V](flash-attn-v2/fa2_split_q_kv.cu)
9. [FA2 Q/K/V 共享存储](flash-attn-v2/fa2_share_qkv.cu) - `sm_80`
   - Q 预先驻留寄存器, SMem 复用
   - 先修 [FA2 K/V 共享存储](flash-attn-v2/fa2_share_kv.cu)
10. [FA2 Q/K/V 共享 + 寄存器预取](flash-attn-v2/fa2_share_qkv_prefetch.cu) - `sm_80`
   - K/V ldmatrix 寄存器双缓冲
   - 先修 [FA2 Q/K/V 共享存储](flash-attn-v2/fa2_share_qkv.cu)
11. [FA2 QK head-dim 分片](flash-attn-v2/fa2_tiling_qk.cu) - `sm_80`
   - Q/K 沿 head dim 分片, V 复用共享空间
   - 先修 [FA2 Split-Q / 共享 K/V](flash-attn-v2/fa2_split_q_kv.cu)
12. [FA2 Q/K/V 分片](flash-attn-v2/fa2_tiling_qkv.cu) - `sm_80`
   - QK、PV 分片与共享内存复用
   - 先修 [FA2 QK head-dim 分片](flash-attn-v2/fa2_tiling_qk.cu)
13. [FA3 WGMMA MHA 导学](flash-attn-v3/fa3_wgmma_attention.cu) - `sm_90a`
   - 一个 warpgroup 的 QK/PV WGMMA; K-major 物理布局、四 lane softmax、FP32 O 累计
   - 先修 [FA2 Split-Q / 共享 K/V](flash-attn-v2/fa2_split_q_kv.cu)
14. [FA3 FP16 / FP8 TMA WGMMA 与 Split-KV](flash-attn-v3/fa3_tma_wgmma_attention.cu) - `sm_90a`
   - SW128 TMA descriptor 与 mbarrier 双缓冲; FP16 MN-major PV 与 E4M3 K-major V 转置、RS P fragment; 因果/完整 Prefill、Split-KV Decode 与 FP32 LSE 合并
   - 先修 [FA3 WGMMA MHA 导学](flash-attn-v3/fa3_wgmma_attention.cu)
15. [FA3 D64 SS PV 与 Intra-WG overlap](flash-attn-v3/fa3_intra_overlap_attention.cu) - `sm_90a`
   - 双 P slot，QK(n) 与 PV(n-1) 两组异步 WGMMA; wait_group 1 后运行 online softmax，wait_group 0 后 rescale O; D64 与 Bc64 的 SS PV fragment 及 TMA slot
   - 先修 [FA3 FP16 / FP8 TMA WGMMA 与 Split-KV](flash-attn-v3/fa3_tma_wgmma_attention.cu)
16. [FA3 Warp Specialization 与 KV Cache 调度](flash-attn-v3/fa3_ws_attention.cu) - `sm_90a`
   - Producer/consumer、setmaxnreg、K/V full-empty mbarrier; 双 consumer warpgroup 的 QK/PV ping-pong；static/dynamic persistent scheduler; ragged cu_seqlens、paged TMA/cp.async gather、append KV、Small-M Decode 与 Split-KV combine; causal/local/softcap mask、FP16/E4M3 输入与独立 CPU reference; FP8 V row-major producer 转置与 col-major TMA 直接搬运
   - 先修 [FA3 D64 SS PV 与 Intra-WG overlap](flash-attn-v3/fa3_intra_overlap_attention.cu)
17. [FA3 Cluster TMA multicast 与 TMA epilogue](flash-attn-v3/fa3_cluster_attention.cu) - `sm_90a`
   - 相邻两个 CTA 的 K/V TMA multicast 与 cluster barrier; RS/SS PV 比较及 P shared scratch; SW128 O staging 与 TMA store；GMMA descriptor start address 字段
   - 先修 [FA3 Warp Specialization 与 KV Cache 调度](flash-attn-v3/fa3_ws_attention.cu)
18. [CuTe FA3 WGMMA MHA 导学](cutlass-cute/fa3/fa3_cute_attention.cu) - `sm_90a`
   - Layout_K_INTER_Atom、TiledMMA、partition_C; CuTe operand fragment 与 warpgroup 同步 API
   - 先修 [FA3 WGMMA MHA 导学](flash-attn-v3/fa3_wgmma_attention.cu)
