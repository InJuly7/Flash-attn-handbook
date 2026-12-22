# 基础导学

每个文件独立运行, 快速复习 Attention 数据流.

1. [naive_attention.cu](naive_attention.cu) - 三个 kernel, 保留 S/P.
2. [stable_softmax.cu](stable_softmax.cu) - 减最大值并归一化.
3. [online_softmax.cu](online_softmax.cu) - 分块更新 m/l.
4. [online_softmax_weighted_sum.cu](online_softmax_weighted_sum.cu) - 在线累计整个 O 行.
5. [tiled_attention.cu](tiled_attention.cu) - Q/K/V 搬运与 online-softmax mainloop, 覆盖尾块和 causal mask.

每个实验从代码进入即可, 输入固定且有独立断言.
