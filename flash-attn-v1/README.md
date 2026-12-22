# FlashAttention V1

[fa1_split_kv.cu](fa1_split_kv.cu) - 用户原有的 Split-KV warp 分工、共享内存 softmax 归约和 P 搬运.

阅读顺序: [Q/K/V 搬运](figure/fa1_0_qkv_stage_thread_layout.svg) → [QK](figure/fa1_1_mma_rounds_smem_acc.svg) → [P shuffle](figure/fa1_2_reg_shuffle_to_smem_p_warp0.svg) → [PV](figure/fa1_3_pv_smem_reg_mma_warp0.svg).
