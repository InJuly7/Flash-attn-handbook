# FlashAttention V2

- [fa2_split_q_kv.cu](fa2_split_q_kv.cu) - Split-Q, 各 warp 维护自己的 Q 行与 O.
- [fa2_share_kv.cu](fa2_share_kv.cu) - K/V SMem 复用.
- [fa2_share_qkv.cu](fa2_share_qkv.cu) - Q 寄存器驻留, Q/K/V SMem 复用.
- [fa2_share_qkv_prefetch.cu](fa2_share_qkv_prefetch.cu) - K/V SMem → Reg 预取.
- [fa2_tiling_qk.cu](fa2_tiling_qk.cu) 和 [fa2_tiling_qkv.cu](fa2_tiling_qkv.cu) - 按 head dim 和 KV 方向分片.

逐线程/寄存器数据流见 [SVG 制图模板](figure/README.md).
