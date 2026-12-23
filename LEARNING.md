# 学习进度

已学习 7 / 18.

修改课程勾选后执行 `python3 tools/handbook.py progress` 同步状态.

<details><summary>基础导学 (0/5)</summary>

- [ ] [Naive MHA](basic/naive_attention.cu) <!-- lesson: basic.naive_attention -->
- [ ] [Stable Softmax](basic/stable_softmax.cu) <!-- lesson: basic.stable_softmax -->
- [ ] [Online Softmax](basic/online_softmax.cu) <!-- lesson: basic.online_softmax -->
- [ ] [Online Softmax + PV](basic/online_softmax_weighted_sum.cu) <!-- lesson: basic.online_softmax_weighted_sum -->
- [ ] [Tiled MHA](basic/tiled_attention.cu) <!-- lesson: basic.tiled_attention -->

</details>

<details><summary>FlashAttention V1 (1/1)</summary>

- [x] [FA1 Split-KV](flash-attn-v1/fa1_split_kv.cu) <!-- lesson: fa1.split_kv -->

</details>

<details><summary>FlashAttention V2 (6/6)</summary>

- [x] [FA2 Split-Q / 共享 K/V](flash-attn-v2/fa2_split_q_kv.cu) <!-- lesson: fa2.split_q_kv -->
- [x] [FA2 K/V 共享存储](flash-attn-v2/fa2_share_kv.cu) <!-- lesson: fa2.share_kv -->
- [x] [FA2 Q/K/V 共享存储](flash-attn-v2/fa2_share_qkv.cu) <!-- lesson: fa2.share_qkv -->
- [x] [FA2 Q/K/V 共享 + 寄存器预取](flash-attn-v2/fa2_share_qkv_prefetch.cu) <!-- lesson: fa2.share_qkv_prefetch -->
- [x] [FA2 QK head-dim 分片](flash-attn-v2/fa2_tiling_qk.cu) <!-- lesson: fa2.tiling_qk -->
- [x] [FA2 Q/K/V 分片](flash-attn-v2/fa2_tiling_qkv.cu) <!-- lesson: fa2.tiling_qkv -->

</details>

<details><summary>FlashAttention V3 (0/5)</summary>

- [ ] [FA3 WGMMA MHA 导学](flash-attn-v3/fa3_wgmma_attention.cu) <!-- lesson: fa3.wgmma_attention -->
- [ ] [FA3 FP16 / FP8 TMA WGMMA 与 Split-KV](flash-attn-v3/fa3_tma_wgmma_attention.cu) <!-- lesson: fa3.tma_wgmma_attention -->
- [ ] [FA3 D64 SS PV 与 Intra-WG overlap](flash-attn-v3/fa3_intra_overlap_attention.cu) <!-- lesson: fa3.intra_overlap_attention -->
- [ ] [FA3 Warp Specialization 与 KV Cache 调度](flash-attn-v3/fa3_ws_attention.cu) <!-- lesson: fa3.ws_attention -->
- [ ] [FA3 Cluster TMA multicast 与 TMA epilogue](flash-attn-v3/fa3_cluster_attention.cu) <!-- lesson: fa3.cluster_attention -->

</details>

<details><summary>CUTLASS / CuTe (0/1)</summary>

- [ ] [CuTe FA3 WGMMA MHA 导学](cutlass-cute/fa3/fa3_cute_attention.cu) <!-- lesson: cute.fa3_attention -->

</details>
