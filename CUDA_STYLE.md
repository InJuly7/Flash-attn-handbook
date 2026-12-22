# CUDA 代码规范

## 1. 就近声明

- kernel 按 Q load、K/V pipeline、QK、Softmax、PV、epilogue 划分局部作用域. R_Q/R_K/R_V 只在实际需要时声明; 跨 tile 的 R_D、m/l 与 pipeline 状态保留其必要生命周期.
- 常量就近用 constexpr, 不修改的坐标和地址用 const; Q/K/V/O 的全局矩阵、batch/head 偏移与局部 tile 偏移分开.
- 跨线程同步块内的全部线程必须到达同一个 barrier; 尾部 predication 仅控制读写或计算.

## 2. 数据搬运统一写法

分配给每个线程的连续元素数先算清楚. 向量化时再按每条指令覆盖的元素数循环.

```cpp
{
    // Br=64, D=128, 256 threads: 每线程搬运 32 个 half.
    constexpr int elems = Br * kHeadDim / kNumThreads;
    const int ld_gmem_q_r = Q_tile_id * Br + tid * elems / kHeadDim;
    const int ld_gmem_q_c = tid * elems % kHeadDim;
    const int st_smem_q_r = tid * elems / kHeadDim;
    const int st_smem_q_c = tid * elems % kHeadDim;
    const half* ld_gmem_q = Q + head_offset + ld_gmem_q_r * kHeadDim + ld_gmem_q_c;
    const uint32_t st_smem_q =
        smem_Q_base_ptr + (st_smem_q_r * (kHeadDim + kPadQ) + st_smem_q_c) * sizeof(half);
#pragma unroll
    for (int i = 0; i < elems; i += 8) {
        CP_ASYNC_CG(st_smem_q + i * sizeof(half), ld_gmem_q + i, 16);
    }
    CP_ASYNC_COMMIT_GROUP();
}
```

- 坐标为 `ld/st_gmem/smem_q/k/v/p/s/o_r/c`, 小写矩阵字母. 地址变量去掉 r/c 后缀. GMem 行以当前 head 的序列为坐标, SMem 行以当前 tile 为坐标.
- 指针以元素计数; inline PTX SMem 地址以字节计数. cp.async 的 shared 地址是 32-bit, 即使 sizeof 参与运算也需保证 asm 的 r 约束.
- ldmatrix 和 MMA fragment 标出每 lane 数据数量及地址提供 lane. x2/x4/trans 的地址和接收寄存器布局分别说明. 写 O 时说明 shuffle 后实际 writer 与每个 writer 的元素数.
- 有 swizzle 时先算逻辑 r/c, 再算 physical offset. 不把逻辑坐标直接混入异或或 padding 字节偏移.
- TMA 由少量线程提交整个 tensor tile: 使用相同的行列变量注明 tile 起点、shape、stride、字节数、提交线程和 mbarrier 归属. 不虚构每线程搬运的元素数.

## 3. 整理上游源码

先保存固定 commit 的原文件和 baseline 编译/运行记录. 阅读时换成上述局部变量、明确坐标、中文注释、LeetCUDA 风格 PTX 宏. 保留实际模板参数、布局、指令约束、同步和流水线顺序. CUTLASS/CuTe 继续使用其真实 layout/partition API, 明确逻辑坐标和每线程 fragment, 与手写 PTX 版本建立对应.

用同一编译目标和输入比较正确性、SASS、寄存器和 SMem; 若 SASS 改变, 在相同 GPU 上交替 A/B 计时并解释差异. 性能优化单独记录机制和收益.
