#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <climits>
#include <algorithm>
using std::max;
#define WARP_SIZE 32
#define DEVICE_INLINE __device__ inline
#define HOST_DEVICE_INLINE __device__ __host__ inline
HOST_DEVICE_INLINE int div_ceil(int a, int b) { return (a + b - 1) / b; }
#define HALF2(value) (reinterpret_cast<half2*>(&(value))[0])

#define LDST128BITS(value) (reinterpret_cast<float4*>(&(value))[0])

#define CP_ASYNC_COMMIT_GROUP() asm volatile("cp.async.commit_group;\n" ::)

#define CP_ASYNC_WAIT_GROUP(n) asm volatile("cp.async.wait_group %0;\n" ::"n"(n))

#define CP_ASYNC_CG(dst, src, bytes) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(static_cast<uint32_t>(dst)), "l"(src), "n"(bytes))

#define LDMATRIX_X2(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(R0), "=r"(R1) : "r"(addr))

#define LDMATRIX_X2_T(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(R0), "=r"(R1) : "r"(addr))

#define LDMATRIX_X4(R0, R1, R2, R3, addr) \
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr))

#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1)             \
    asm volatile(                                                               \
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, " \
        "%4, %5}, {%6, %7}, {%8, %9};\n"                                        \
        : "=r"(RD0), "=r"(RD1)                                                  \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))

// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// FP32 累加版本: 使用 4 个输出寄存器(RD0-RD3), A/B 输入仍为 FP16.
// C 矩阵包含 16*8=128 个元素, 由 32 个线程分担; 每线程保存 4 个 FP32 值, 占用 4 个 uint32 寄存器.
#define HMMA16816F32(RD0, RD1, RD2, RD3, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1, RC2, RC3) \
    asm volatile(                                                                          \
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, "                  \
        "%3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"                         \
        : "=r"(RD0), "=r"(RD1), "=r"(RD2), "=r"(RD3)                                       \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1), "r"(RC2), "r"(RC3))

static constexpr int kWarpSize = 32;

template <const int kWarpWidth = kWarpSize, typename T = float>
__device__ __forceinline__ T warp_reduce_sum(T val) {
#pragma unroll
    for (int mask = kWarpWidth >> 1; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, kWarpWidth);
    }
    return val;
}

// 通用的线程束内最大值归约
template <const int kWarpWidth = kWarpSize, typename T = float>
__device__ __forceinline__ T warp_reduce_max(T val) {
#pragma unroll
    for (int mask = kWarpWidth >> 1; mask >= 1; mask >>= 1) {
        val = max(val, __shfl_xor_sync(0xffffffff, val, mask, kWarpWidth));
    }
    return val;
}

template <typename T, int M, const int N, const int K = 2>
__device__ inline void fill_3D_regs(T (&R)[M][N][K], T val) {
#pragma unroll
    for (int i = 0; i < M; ++i)
#pragma unroll
        for (int j = 0; j < N; ++j)
#pragma unroll
            for (int k = 0; k < K; ++k) R[i][j][k] = val;
}

template <typename T, int M, const int N = 2>
__device__ inline void fill_2D_regs(T (&R)[M][N], T val) {
#pragma unroll
    for (int i = 0; i < M; ++i)
#pragma unroll
        for (int j = 0; j < N; ++j) R[i][j] = val;
}

// kPad*=0 分支使用紧凑的 XOR 地址重排, 对应 MMA 的 K=16.
template <int kColStride = 16>
__device__ __forceinline__ int swizzle(int row, int col) {
    static_assert(kColStride == 16, "This standalone kernel uses MMA K=16");
    return (((col >> 3) ^ (row >> 2)) & 1) << 3;
}

// 使用 m16n8k16 MMA 指令实现 FlashAttention-2
// 面试要点(FlashAttention-2算法):
//   1. 核心问题:标准注意力计算 的 O(N^2) 中间矩阵 (S=QK^T) 必须写入 HBM,
//      但 HBM 带宽是瓶颈 -> FlashAttention-2用 分块和在线 softmax 避免写回
//   2. FA 三板斧:
//      a) 分块: Q 分块 [Br,d],K/V 沿序列长度方向 分块 [Bc,d]
//      b) 在线 softmax: 迭代更新 m(行max) 和 l(行sum),无需全局同步
//      c) 反向重计算: 反向传播时重新计算 S/P,而非存储中间矩阵
//   3. Split-Q 设计: 所有 线程束 共享同一块 K,各 线程束 处理 Q 的不同行片段
//      - warp_KV=0(所有 线程束 共享 K),warp_QP=warp_id(各 线程束 不同 Q 行)
//      - 优点:减少 线程束 间通信和寄存器交换
//   4. 在线重缩放公式(FA 核心,arXiv:2307.08691):
//      对每个 K/V 分块依次执行:
//        S_cur = Q @ K^T                         // 未缩放,存入 R_S
//        m_new = max(m_old, row_max(S_cur * scale))
//        P_cur = exp(S_cur * scale - m_new)      // <- 写回 R_S 寄存器!
//        l_new = exp(m_old - m_new) * l_old + row_sum(P_cur)
//        O_new = diag(exp(m_old - m_new)) * O_old + P_cur @ V
//      O_final = O_new / l_final
//   5. 为什么 R_S 可以直接用作 P@V 的 A 矩阵?
//      - R_S 经过 softmax 后,存储的是 P = exp(S - m),数据仍然是 half 精度
//      - 当前实现依赖 m16n8k16 这一路径下约定好的 寄存器片段布局,使 softmax
//        后的 P 可以继续留在 R_S 中供后面的 P@V 直接消费
//      - 这是此实现的寄存器布局复用技巧,不要背成"所有 MMA A/C 寄存器片段
//        都天然同构"的通用结论
//
// 网格维度: ((N + 63) / 64, B * H, 1), Br=64
// 线程块维度: (128, 1, 1), kNumThreads=kWarpSize*kMmaTileSeqLenQ*kMmaTileSeqLenK=128

// FlashAttention-2 按 Q 行划分的核函数(完整实现)
// Q,K,V,O: [batch_size, num_heads, seq_len, head_dim], [B,H,N,d]
//
// 分块设计(以 kHeadDim=64 为例):
//   Br = kMmaAtomM * kMmaTileSeqLenQ * kValTileSeqLenQ = 16*{4,8}*1 = {64,128}
//   Bc = kMmaAtomN * kMmaTileSeqLenK * kValTileSeqLenK = 8*1*8  = 64
//   线程束布局: 4 个线程束, warp_QP 0~3 各处理 16 行, warp_KV=0 共享 K
//
// 执行流程:
//   预加载 Q[Br,d] 到 共享内存(只加载一次,split-Q 的核心优势)
//   外循环: 沿 K 序列分块迭代 (Tc = seqlen/Bc)
//   cp.async 加载当前 V + 预加载下一个 K(多级缓冲流水线)
//   Q@K^T - 沿头维度执行内层循环 -> ldmatrix Q/K -> HMMA16816
//   数值稳定的在线 softmax - 在线程束内按行归约最大值 -> exp(S*scale - max)
//         -> 关键: 将 P 写回 R_S 寄存器(替换 S),R_S 现在存储 P 矩阵
//   P@V - 沿 V_Bc 内循环 -> ldmatrix 转置的 V -> 直接用 R_S 做 A
//         -> 当前实现依赖同一组寄存器布局约定,避免为 P@V 额外重组 P 寄存器片段
//   在线重缩放 - O_new = exp(m_old-m_new)*O_old + P@V
//   最终归一化: O_final = (1/l_final) * O_final
//   输出收尾: 在线程束内交换并拼接数据, 以 128 位向量写回
//
// * 行填充与手动 XOR 地址重排的性能分析结论(SM120, B=1,H=32,N=4096,D=64):
//   - XOR 能消除目标 ldmatrix 的线程访问模式 的共享内存存储体冲突,但收益是局部的;
//     XOR 本身及 `% 2` 的计算不是主要瓶颈,nvcc 已能将该式化简为 位运算.
//   - 紧凑 Q/K/V XOR 重排改变了 cp.async 的共享内存目标地址模式:LDGSTS
//     访问波次数从行填充版本 的 30.15M 增至 68.16M(2.26x),long-scoreboard,
//     LG-throttle,MIO-throttle 分别约为行填充版本的 3.25x,2.74x,1.60x.
//   - 紧凑 XOR 重排虽节省约 5 KiB 共享内存,但没有提高此核函数的驻留率;
//     最终约 120.0 TFLOPS,显著低于 Q/K/V kPad=8 的 166.6 TFLOPS.
//   - 所以当前核函数 默认对 Q/K/V 都用 kPad=8.保留地址重排路径是为了学习和消融:
//     评价共享内存布局 必须同时观察 ldmatrix 读取与 cp.async/LDGSTS 写入,不能只看存储体冲突计数器,也不能只优化 XOR 地址算术.

template <const int kHeadDim,          // 每个注意力头的维度 D, 本程序支持 64 和 128
          const int kMmaAtomM,         // MMA 指令的 M 维度, 取 16
          const int kMmaAtomN,         // MMA 指令的 N 维度, 取 8
          const int kMmaAtomK,         // MMA 指令的归约维度 K, 取 16
          const int kMmaAccF32,        // 累加精度: 0 为 FP16, 1 为 FP32; 本程序取 1
          const int kMmaTileSeqLenQ,   // QK 计算沿 Q 行方向分配的线程束组数, 取 4, 基础行数为 16
          const int kMmaTileSeqLenK,   // QK 计算沿 K 行方向分配的线程束组数, 取 1, 基础列数为 8
          const int kMmaTileSeqLenP,   // PV 计算沿输出行方向分配的线程束组数, 必须等于 kMmaTileSeqLenQ
          const int kMmaTileHeadDimV,  // PV 计算沿输出列方向分配的线程束组数, 取 1
          const int kValTileSeqLenQ,   // 每个线程束组沿 Q 行方向计算的片段数, 取 1, 每束处理 16 行
          const int kValTileSeqLenK,   // 每个线程束组沿 K 行方向计算的片段数, 取 8, 覆盖 8*8=64 列分数
          const int kValTileSeqLenP,   // 每个线程束组沿 PV 输出行方向计算的片段数, 取 1
          const int kValTileHeadDimV,  // 每个线程束组沿 PV 输出列方向计算的片段数, 取 kHeadDim/(8*kMmaTileHeadDimV)
          const int kStagesK,          // K 的流水线缓冲槽数量, 本程序支持 1 和 2; Q/V 各保留一个缓冲区
          const int kPadQ,             // Q 的每行填充元素数; 取 0 时使用紧凑 XOR 地址重排, 本程序取 8
          const int kPadK,             // K 的每行填充元素数; 取 0 时使用紧凑 XOR 地址重排, 本程序取 8
          const int kPadV>             // V 的每行填充元素数; 取 0 时使用紧凑 XOR 地址重排, 本程序取 8
__global__ void __launch_bounds__(kWarpSize* kMmaTileSeqLenQ* kMmaTileSeqLenK)
    flash_attn_mma_stages_split_q(half* Q, half* K, half* V, half* O, int N, int H) {
    static_assert(kStagesK == 1 || kStagesK == 2, "This standalone pipeline supports K stages 1/2");
    static_assert(kMmaAccF32 == 0 || kMmaAccF32 == 1, "kMmaAccF32 must be 0 or 1");
    static_assert(kPadQ >= 0 && kPadK >= 0 && kPadV >= 0, "Q/K/V padding must be non-negative");
    constexpr int kNRegs = kMmaAccF32 ? 4 : 2;
    constexpr bool kSwizzleQ = kPadQ == 0;
    constexpr bool kSwizzleK = kPadK == 0;
    constexpr bool kSwizzleV = kPadV == 0;
    constexpr int Br = kMmaAtomM * kMmaTileSeqLenQ * kValTileSeqLenQ;           // 16*4*1=64
    constexpr int Bc = kMmaAtomN * kMmaTileSeqLenK * kValTileSeqLenK;           // 8*1*8=64
    constexpr int kNumThreads = kWarpSize * kMmaTileSeqLenQ * kMmaTileSeqLenK;  // 32*4*1=128
    const int batch = blockIdx.y / H;                                           // 批次编号
    const int head = blockIdx.y % H;                                            // 注意力头编号
    const int q_tile_id = blockIdx.x;                                           // 当前 Q 行分块的编号, 每块包含 Br 行
    const int tid = threadIdx.x;
    const int head_offset = (batch * H * N + head * N) * kHeadDim;

    // 每个输入的 padding 与 XOR 重排互斥.
    // kPadQ/K/V > 0 时, Q/K/V 分别使用带行填充的行主序布局;
    // kPadQ/K/V == 0 时使用紧凑 XOR 地址重排.
    // 重排后的物理布局为 [col / 16][row][16]; swizzle<16>() 在最后一个含 16 个 half 的小块内选择 0 或 8 的列偏移.
    extern __shared__ half smem[];
    constexpr int Q_tile_size = Br * (kHeadDim + kPadQ);
    constexpr int K_tile_size = Bc * (kHeadDim + kPadK);
    half* Q_tile_smem = smem;
    half* K_tile_smem = Q_tile_smem + Q_tile_size;
    half* V_tile_smem = K_tile_smem + kStagesK * K_tile_size;

    uint32_t smem_Q_base_ptr = __cvta_generic_to_shared(Q_tile_smem);
    uint32_t smem_K_base_ptr = __cvta_generic_to_shared(K_tile_smem);
    uint32_t smem_V_base_ptr = __cvta_generic_to_shared(V_tile_smem);

    // 加载 Q[Br, d] 到 共享内存(整个外循环只加载一次)
    {
        constexpr int elems = Br * kHeadDim / kNumThreads;
        const int ld_gmem_q_r = q_tile_id * Br + tid * elems / kHeadDim;
        const int ld_gmem_q_c = tid * elems % kHeadDim;
        const int st_smem_q_r = tid * elems / kHeadDim;
        const int st_smem_q_c = tid * elems % kHeadDim;
        const half* q_start = Q + head_offset;
        if (ld_gmem_q_r >= N) return;
        const half* ld_gmem_q = q_start + (ld_gmem_q_r * kHeadDim + ld_gmem_q_c);
        if constexpr (kSwizzleQ) {
#pragma unroll
            for (int i = 0; i < elems; i += 8) {
                const int st_smem_q_chunk_c = st_smem_q_c + i;
                uint32_t st_smem_q = smem_Q_base_ptr + ((st_smem_q_chunk_c / kMmaAtomK) * Br * kMmaAtomK + st_smem_q_r * kMmaAtomK +
                                                        swizzle<kMmaAtomK>(st_smem_q_r, st_smem_q_chunk_c % kMmaAtomK)) *
                                                           sizeof(half);
                CP_ASYNC_CG(st_smem_q, ld_gmem_q + i, 16);
            }
        } else {
            uint32_t st_smem_q = smem_Q_base_ptr + (st_smem_q_r * (kHeadDim + kPadQ) + st_smem_q_c) * sizeof(half);
#pragma unroll
            for (int i = 0; i < elems; i += 8) {
                CP_ASYNC_CG(st_smem_q + i * sizeof(half), ld_gmem_q + i, 16);
            }
        }
        CP_ASYNC_COMMIT_GROUP();
    }

    // 预加载前 (kStagesK-1) 个 K 分块(多级缓冲流水线 预热)
    if constexpr (kStagesK > 1) {
#pragma unroll
        for (int stage = 0; stage < (kStagesK - 1); ++stage) {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_k_r = stage * Bc + tid * elems / kHeadDim;
            const int ld_gmem_k_c = tid * elems % kHeadDim;
            const int st_smem_k_r = tid * elems / kHeadDim;
            const int st_smem_k_c = tid * elems % kHeadDim;
            const half* k_start = K + head_offset;
            const half* ld_gmem_k = k_start + (ld_gmem_k_r * kHeadDim + ld_gmem_k_c);
            if constexpr (kSwizzleK) {
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    const int st_smem_k_chunk_c = st_smem_k_c + i;
                    uint32_t st_smem_k =
                        smem_K_base_ptr + (stage * K_tile_size + (st_smem_k_chunk_c / kMmaAtomK) * Bc * kMmaAtomK + st_smem_k_r * kMmaAtomK +
                                           swizzle<kMmaAtomK>(st_smem_k_r, st_smem_k_chunk_c % kMmaAtomK)) *
                                              sizeof(half);
                    CP_ASYNC_CG(st_smem_k, ld_gmem_k + i, 16);
                }
            } else {
                uint32_t st_smem_k = smem_K_base_ptr + (stage * K_tile_size + st_smem_k_r * (kHeadDim + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                }
            }
            CP_ASYNC_COMMIT_GROUP();
        }
        CP_ASYNC_WAIT_GROUP(kStagesK - 2);
        __syncthreads();
    }

    const int Tc = (N + Bc - 1) / Bc;
    const int lane_id = tid % kWarpSize;
    const int warp_QP = tid / kWarpSize;  // Split-Q: 每个 线程束 处理不同的 Q 行片段
    constexpr int warp_KV = 0;            // 所有线程束共享 K(减少跨 线程束 通信)

    // 跨 K/V 分块保留的在线 softmax 状态
    // lane_block_row_max_old[i][r]: 当前线程束第 i 个行片段中, 第 r 组行的累计最大值
    // lane_block_row_sum_old[i][r]: 同一组行的累计指数和 l
    float lane_block_row_max_old[kValTileSeqLenQ][2];
    float lane_block_row_sum_old[kValTileSeqLenQ][2];
    fill_2D_regs<float, kValTileSeqLenQ, 2>(lane_block_row_max_old, -INFINITY);
    fill_2D_regs<float, kValTileSeqLenQ, 2>(lane_block_row_sum_old, 0.0f);

    // R_D 跨 KV 迭代累计输出;Q/K/V 寄存器片段 则在各自 矩阵乘法内部就近声明.
    // MMA FP16 累加每个寄存器片段 用 2 个 uint32,FP32 累加用 4 个.
    // 累计输出分子, 最后归一化得到输出
    uint32_t R_D[kValTileSeqLenP][kValTileHeadDimV][kNRegs];
    fill_3D_regs<uint32_t, kValTileSeqLenP, kValTileHeadDimV, kNRegs>(R_D, 0);

#pragma unroll 1
    // Q 由 blockIdx.x 固定到当前 Q 分块
    // K/V 的序列遍历始终从第 0 个分块开始, 后续在外循环里不断递增到第 1/2/3/.../Tc-1 个分块.
    // 外循环: 沿 K 序列迭代, 每次迭代处理一个 K[Bc,d] + V[Bc,d] 分块
    for (int tile_K_seqlen = 0; tile_K_seqlen < Tc; ++tile_K_seqlen) {
        int smem_sel = tile_K_seqlen % kStagesK;

        // 异步加载 K/V 分块(多级缓冲流水线)
        // kStagesK > 1: 加载当前 V 分块, 之后按流水线预取下一个空闲 K 分块
        // kStagesK = 1: 加载当前 V 分块, 之后搬运当前 K(slot0) 块
        {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_v_r = tile_K_seqlen * Bc + tid * elems / kHeadDim;
            const int ld_gmem_v_c = tid * elems % kHeadDim;
            const int st_smem_v_r = tid * elems / kHeadDim;
            const int st_smem_v_c = tid * elems % kHeadDim;
            const half* v_start = V + head_offset;
            const half* ld_gmem_v = v_start + (ld_gmem_v_r * kHeadDim + ld_gmem_v_c);
            if constexpr (kSwizzleV) {
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    const int st_smem_v_chunk_c = st_smem_v_c + i;
                    uint32_t st_smem_v = smem_V_base_ptr + ((st_smem_v_chunk_c / kMmaAtomK) * Bc * kMmaAtomK + st_smem_v_r * kMmaAtomK +
                                                            swizzle<kMmaAtomK>(st_smem_v_r, st_smem_v_chunk_c % kMmaAtomK)) *
                                                               sizeof(half);
                    CP_ASYNC_CG(st_smem_v, ld_gmem_v + i, 16);
                }
            } else {
                uint32_t st_smem_v = smem_V_base_ptr + (st_smem_v_r * (kHeadDim + kPadV) + st_smem_v_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
                }
            }
            CP_ASYNC_COMMIT_GROUP();
        }

        if constexpr (kStagesK > 1) {
            // 多级缓冲流水线 next slot, 为前一个slot
            const int smem_sel_next = (tile_K_seqlen + (kStagesK - 1)) % kStagesK;
            // 预取下一个 K 分块
            if ((tile_K_seqlen + 1) < Tc) {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_k_r = (tile_K_seqlen + 1) * Bc + tid * elems / kHeadDim;
                const int ld_gmem_k_c = tid * elems % kHeadDim;
                const int st_smem_k_r = tid * elems / kHeadDim;
                const int st_smem_k_c = tid * elems % kHeadDim;
                const half* k_start = K + head_offset;
                const half* ld_gmem_k = k_start + (ld_gmem_k_r * kHeadDim + ld_gmem_k_c);
                if constexpr (kSwizzleK) {
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        const int st_smem_k_chunk_c = st_smem_k_c + i;
                        uint32_t st_smem_k =
                            smem_K_base_ptr + (smem_sel_next * K_tile_size + (st_smem_k_chunk_c / kMmaAtomK) * Bc * kMmaAtomK +
                                               st_smem_k_r * kMmaAtomK + swizzle<kMmaAtomK>(st_smem_k_r, st_smem_k_chunk_c % kMmaAtomK)) *
                                                  sizeof(half);
                        CP_ASYNC_CG(st_smem_k, ld_gmem_k + i, 16);
                    }
                } else {
                    uint32_t st_smem_k =
                        smem_K_base_ptr + (smem_sel_next * K_tile_size + st_smem_k_r * (kHeadDim + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                    }
                }
                CP_ASYNC_COMMIT_GROUP();
            }
        } else {
            // kStagesK == 1: 加载当前计算的 K 分块
            {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_k_r = tile_K_seqlen * Bc + tid * elems / kHeadDim;
                const int ld_gmem_k_c = tid * elems % kHeadDim;
                const int st_smem_k_r = tid * elems / kHeadDim;
                const int st_smem_k_c = tid * elems % kHeadDim;
                const half* k_start = K + head_offset;
                const half* ld_gmem_k = k_start + (ld_gmem_k_r * kHeadDim + ld_gmem_k_c);
                if constexpr (kSwizzleK) {
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        const int st_smem_k_chunk_c = st_smem_k_c + i;
                        uint32_t st_smem_k =
                            smem_K_base_ptr + (smem_sel * K_tile_size + (st_smem_k_chunk_c / kMmaAtomK) * Bc * kMmaAtomK + st_smem_k_r * kMmaAtomK +
                                               swizzle<kMmaAtomK>(st_smem_k_r, st_smem_k_chunk_c % kMmaAtomK)) *
                                                  sizeof(half);
                        CP_ASYNC_CG(st_smem_k, ld_gmem_k + i, 16);
                    }
                } else {
                    uint32_t st_smem_k = smem_K_base_ptr + (smem_sel * K_tile_size + st_smem_k_r * (kHeadDim + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                    }
                }
                CP_ASYNC_COMMIT_GROUP();
            }
        }

        // Q@K^T = S[Br, Bc] - 沿头维度执行 D/kMmaAtomK 次内层循环
        // kStagesK == 1: 刚提交当前 K 的 cp.async,必须同步搬运完成后才能使用 ldmatrix 读取.
        // kStagesK > 1: K 已在上一轮预取并等待就绪(初始化阶段或上一轮迭代末尾),此处无需同步.
        if constexpr (kStagesK == 1) {
            CP_ASYNC_WAIT_GROUP(0);
            __syncthreads();
        }

        // R_S / R_O / R_D 都按 mma.sync.aligned.m16n8k16 的寄存器片段约定存储.
        // FP16 累加: 每个分块 2 个 uint32(4 half);FP32 累加: 每个分块 4 个 uint32(4 f32).
        // 后续 softmax,P@V 和在线重缩放 都直接围绕这组寄存器片段布局做寄存器内变换.
        uint32_t R_S[kValTileSeqLenQ][kValTileSeqLenK][kNRegs];  // S=Q@K^T / P=softmax(S)
        fill_3D_regs<uint32_t, kValTileSeqLenQ, kValTileSeqLenK, kNRegs>(R_S, 0);
#pragma unroll
        for (int tile_K_d = 0; tile_K_d < (kHeadDim / kMmaAtomK); ++tile_K_d) {
            uint32_t R_Q[kValTileSeqLenQ][4];  // Q 寄存器片段, 仅当前 D 分块有效
            uint32_t R_K[kValTileSeqLenK][2];  // K 寄存器片段, 仅当前 D 分块有效

            // Q @ K^T: 4 个 warp 按 4 组 query 行,1 组 key 列排列(Split-Q).
            // warp_QP = warp_id, warp_KV = 0; 每条 MMA 指令产生 16 * 8 个分数,
            // 归约维度 tile_Dqk: 16, 由 tile_K_d 循环, 沿头维度 D 累加.
            //
            //                 | warp_KV 0 |
            //     ------------+-----------+
            //     warp_QP 0   |  warp 0   |
            //     warp_QP 1   |  warp 1   |
            //     warp_QP 2   |  warp 2   |
            //     warp_QP 3   |  warp 3   |
            //
            // 每个 warp 每轮计算一个 16 * 8 片段, 每轮整体覆盖 64 * 8 个分数.
            // tile_K_d 循环结束后, 每个 warp 覆盖 (16 * 8) * 8 = 16 * 64 个分数.
            //
            // kMmaTileSeqLenQ = 4, QK 计算沿 Q 行方向分配的线程束组数, 取 4, 基础行数为16,
            // kValTileSeqLenQ = 1, 每个线程束组沿 Q 行方向计算的片段数, 取 1, 每束处理 16 行,
            // 对应 Br = 16 * kMmaTileSeqLenQ * kValTileSeqLenQ = 64
            //
            // kMmaTileSeqLenK = 1, QK 计算沿 K 行方向分配的线程束组数, 取 1, 基础列数为 8,
            // kValTileSeqLenK = 8. 每个线程束组沿 K 行方向计算的片段数, 取 8, 覆盖 8*8=64 列分数
            // 对应 Bc = 8 * kMmaTileSeqLenK * kValTileSeqLenK = 64
            //
            // 整个 block 覆盖 Br * Bc = 64 * 64.
            // 行列编号均相对于当前 Q/K 分块;各 warp 读取相同的 K 分块,负责不同的 Q 行.
            //
            //                              K 对应的分数列
            //                 |  0-7 | 8-15 |16-23 |24-31 |32-39 |40-47 |48-55 |56-63 |
            //     ------------+------+------+------+------+------+------+------+------+
            //     Q 行   0-15 |   0  |   0  |   0  |   0  |   0  |   0  |   0  |   0  | warp_QP 0
            //           16-31 |   1  |   1  |   1  |   1  |   1  |   1  |   1  |   1  | warp_QP 1
            //           32-47 |   2  |   2  |   2  |   2  |   2  |   2  |   2  |   2  | warp_QP 2
            //           48-63 |   3  |   3  |   3  |   3  |   3  |   3  |   3  |   3  | warp_QP 3

#pragma unroll
            for (int i = 0; i < kValTileSeqLenQ; ++i) {
                constexpr int elems = kMmaAtomM * kMmaAtomK / WARP_SIZE;
                const int ld_smem_q_r = warp_QP * (kMmaAtomM * kValTileSeqLenQ) + i * kMmaAtomM + lane_id % kMmaAtomM;
                const int ld_smem_q_c = tile_K_d * kMmaAtomK + (lane_id / kMmaAtomM) * elems;
                uint32_t ld_smem_q;
                if constexpr (kSwizzleQ) {
                    ld_smem_q = smem_Q_base_ptr + ((ld_smem_q_c / kMmaAtomK) * Br * kMmaAtomK + ld_smem_q_r * kMmaAtomK +
                                                   swizzle<kMmaAtomK>(ld_smem_q_r, ld_smem_q_c % kMmaAtomK)) *
                                                      sizeof(half);
                } else {
                    ld_smem_q = smem_Q_base_ptr + (ld_smem_q_r * (kHeadDim + kPadQ) + ld_smem_q_c) * sizeof(half);
                }
                // ldmatrix.x4: 加载 Q 的 m16k16 片段到 R_Q
                LDMATRIX_X4(R_Q[i][0], R_Q[i][1], R_Q[i][2], R_Q[i][3], ld_smem_q);
            }

#pragma unroll
            for (int j = 0; j < kValTileSeqLenK; ++j) {
                // x2: 每 lane 接收 4 个 half, 前 16 个 lane 各提供 8 个 half 的地址.
                constexpr int elems = kMmaAtomN * kMmaAtomK / WARP_SIZE;
                const int ld_smem_k_r = warp_KV * (kMmaAtomN * kValTileSeqLenK) + j * kMmaAtomN + lane_id % kMmaAtomN;
                const int ld_smem_k_c = tile_K_d * kMmaAtomK + ((lane_id / kMmaAtomN) % 2) * (2 * elems);
                uint32_t ld_smem_k;
                if constexpr (kSwizzleK) {
                    ld_smem_k = smem_K_base_ptr + (smem_sel * K_tile_size + (ld_smem_k_c / kMmaAtomK) * Bc * kMmaAtomK + ld_smem_k_r * kMmaAtomK +
                                                   swizzle<kMmaAtomK>(ld_smem_k_r, ld_smem_k_c % kMmaAtomK)) *
                                                      sizeof(half);
                } else {
                    ld_smem_k = smem_K_base_ptr + (smem_sel * K_tile_size + ld_smem_k_r * (kHeadDim + kPadK) + ld_smem_k_c) * sizeof(half);
                }
                // ldmatrix.x2: 加载 K 的 k16n8 片段到 R_K
                LDMATRIX_X2(R_K[j][0], R_K[j][1], ld_smem_k);
            }

            // MMA: S[tile] += Q[tile] @ K^T[tile]
#pragma unroll
            for (int i = 0; i < kValTileSeqLenQ; ++i) {
#pragma unroll
                for (int j = 0; j < kValTileSeqLenK; ++j) {
                    if constexpr (kMmaAccF32) {
                        HMMA16816F32(R_S[i][j][0],
                                     R_S[i][j][1],
                                     R_S[i][j][2],
                                     R_S[i][j][3],
                                     R_Q[i][0],
                                     R_Q[i][1],
                                     R_Q[i][2],
                                     R_Q[i][3],
                                     R_K[j][0],
                                     R_K[j][1],
                                     R_S[i][j][0],
                                     R_S[i][j][1],
                                     R_S[i][j][2],
                                     R_S[i][j][3]);
                    } else {
                        HMMA16816(R_S[i][j][0],
                                  R_S[i][j][1],
                                  R_Q[i][0],
                                  R_Q[i][1],
                                  R_Q[i][2],
                                  R_Q[i][3],
                                  R_K[j][0],
                                  R_K[j][1],
                                  R_S[i][j][0],
                                  R_S[i][j][1]);
                    }
                }
            }
        }  // 头维度 D 的分块循环结束
        __syncthreads();

        // 数值稳定的在线 softmax: 按行求最大值, 计算指数和, 再将 P 写回 R_S
        // m16n8k16 的 MMA 输出 C 片段布局(PTX 指令集对应的线程寄存器分布):
        //   - FP16 累加: R_S[i][j][0] 打包 第 0~7 行的 {c0,c1}; FP32 累加: reg[0:2] 分别存两值
        //   - FP16 累加: R_S[i][j][1] 打包 第 8~15 行的 {c2,c3}; FP32 累加: reg[2:4] 分别存两值
        //   - 线程 0~3 持有 第 0 行的片段,线程 4~7 持有 第 1 行,...,线程 28~31 持有 第 7 行
        //   - 第 8~15 行 使用相同 线程 分组;
        //   - softmax 后两行的 P 都压缩为前两个 uint32

        float lane_row_max_new[kValTileSeqLenQ][2];
        fill_2D_regs<float, kValTileSeqLenQ, 2>(lane_row_max_new, -INFINITY);

        const float scale = 1.0f / sqrtf((float)kHeadDim);
        // 每线程遍历全部 kValTileSeqLenK 个列片段, 归约得到最大值
#pragma unroll
        for (int i = 0; i < kValTileSeqLenQ; ++i) {
#pragma unroll
            for (int j = 0; j < kValTileSeqLenK; ++j) {
                float tmp_max_0, tmp_max_1;
                if constexpr (kMmaAccF32) {
                    float* t_fptr_S = reinterpret_cast<float*>(&R_S[i][j][0]);
                    tmp_max_0 = max(t_fptr_S[0], t_fptr_S[1]) * scale;
                    tmp_max_1 = max(t_fptr_S[2], t_fptr_S[3]) * scale;
                } else {
                    float2 t_reg_S_0 = __half22float2(HALF2(R_S[i][j][0]));  // 第 0~7 行:  {c0, c1}
                    float2 t_reg_S_1 = __half22float2(HALF2(R_S[i][j][1]));  // 第 8~15 行: {c2, c3}
                    tmp_max_0 = max(t_reg_S_0.x, t_reg_S_0.y) * scale;
                    tmp_max_1 = max(t_reg_S_1.x, t_reg_S_1.y) * scale;
                }
                lane_row_max_new[i][0] = max(lane_row_max_new[i][0], tmp_max_0);
                lane_row_max_new[i][1] = max(lane_row_max_new[i][1], tmp_max_1);
            }
            // 线程束内归约最大值: QK 计算中 kWarpWidth=4,
            // 每组连续的 4 个线程共同处理同一行.
            lane_row_max_new[i][0] = warp_reduce_max<4, float>(lane_row_max_new[i][0]);
            lane_row_max_new[i][1] = warp_reduce_max<4, float>(lane_row_max_new[i][1]);
        }

        float lane_row_sum_new[kValTileSeqLenQ][2];
        fill_2D_regs<float, kValTileSeqLenQ, 2>(lane_row_sum_new, 0.0f);

#pragma unroll
        // 计算 P = exp(S*scale - m_new), 并写回 R_S
        for (int i = 0; i < kValTileSeqLenQ; ++i) {
            // m_new = max(m_old, m_cur)
            float block_row_max_new_0 = max(lane_block_row_max_old[i][0], lane_row_max_new[i][0]);
            float block_row_max_new_1 = max(lane_block_row_max_old[i][1], lane_row_max_new[i][1]);

#pragma unroll
            for (int j = 0; j < kValTileSeqLenK; ++j) {
                if constexpr (kMmaAccF32) {
                    float* t_fptr_S = reinterpret_cast<float*>(&R_S[i][j][0]);
                    half* t_hptr_S = reinterpret_cast<half*>(&R_S[i][j][0]);
                    t_fptr_S[0] = __expf(__fmaf_rn(t_fptr_S[0], scale, -block_row_max_new_0));
                    t_fptr_S[1] = __expf(__fmaf_rn(t_fptr_S[1], scale, -block_row_max_new_0));
                    t_fptr_S[2] = __expf(__fmaf_rn(t_fptr_S[2], scale, -block_row_max_new_1));
                    t_fptr_S[3] = __expf(__fmaf_rn(t_fptr_S[3], scale, -block_row_max_new_1));
                    lane_row_sum_new[i][0] += (t_fptr_S[0] + t_fptr_S[1]);
                    lane_row_sum_new[i][1] += (t_fptr_S[2] + t_fptr_S[3]);
                    t_hptr_S[0] = __float2half_rn(t_fptr_S[0]);
                    t_hptr_S[1] = __float2half_rn(t_fptr_S[1]);
                    t_hptr_S[2] = __float2half_rn(t_fptr_S[2]);
                    t_hptr_S[3] = __float2half_rn(t_fptr_S[3]);
                } else {
                    float2 t_reg_S_0 = __half22float2(HALF2(R_S[i][j][0]));
                    float2 t_reg_S_1 = __half22float2(HALF2(R_S[i][j][1]));
                    t_reg_S_0.x = __expf(__fmaf_rn(t_reg_S_0.x, scale, -block_row_max_new_0));
                    t_reg_S_0.y = __expf(__fmaf_rn(t_reg_S_0.y, scale, -block_row_max_new_0));
                    t_reg_S_1.x = __expf(__fmaf_rn(t_reg_S_1.x, scale, -block_row_max_new_1));
                    t_reg_S_1.y = __expf(__fmaf_rn(t_reg_S_1.y, scale, -block_row_max_new_1));
                    lane_row_sum_new[i][0] += (t_reg_S_0.x + t_reg_S_0.y);
                    lane_row_sum_new[i][1] += (t_reg_S_1.x + t_reg_S_1.y);
                    HALF2(R_S[i][j][0]) = __float22half2_rn(t_reg_S_0);
                    HALF2(R_S[i][j][1]) = __float22half2_rn(t_reg_S_1);
                }
            }

            // 线程束内求和归约: kWarpWidth=4, 与最大值归约采用相同分组
            lane_row_sum_new[i][0] = warp_reduce_sum<4, float>(lane_row_sum_new[i][0]);
            lane_row_sum_new[i][1] = warp_reduce_sum<4, float>(lane_row_sum_new[i][1]);
        }
        __syncthreads();

        // P@V - P[Br,Bc] @ V[Bc,d] = O[Br,d]
        // 计算 P@V 前等待 V 搬运完成
        if constexpr (kStagesK > 1) {
            if ((tile_K_seqlen + 1) < Tc) {
                CP_ASYNC_WAIT_GROUP(1);
            } else {
                CP_ASYNC_WAIT_GROUP(0);
            }
        } else {
            CP_ASYNC_WAIT_GROUP(0);
        }
        __syncthreads();

        uint32_t R_O[kValTileSeqLenP][kValTileHeadDimV][kNRegs];  // 当前 K/V 分块对输出分子的贡献
        fill_3D_regs<uint32_t, kValTileSeqLenP, kValTileHeadDimV, kNRegs>(R_O, 0);

        // tile_V_Bc: 遍历 P 的列分块, 每次处理 kMmaAtomK = 16 列
        // Bc=64, kMmaAtomK=16,因此每轮 KV 分块 执行 4 次,
#pragma unroll
        for (int tile_V_Bc = 0; tile_V_Bc < (Bc / kMmaAtomK); ++tile_V_Bc) {
            uint32_t R_V[kValTileHeadDimV][2];  // V 寄存器片段, 仅当前 PV 分块有效

            // P @ V: 4 个 warp 按 4 组 query 行,1 组输出列排列(Split-Q).
            // 归约维度 kMmaAtomK = 16,由 tile_V_Bc 循环沿 Bc 累加,共执行 64 / 16 = 4 轮.
            // tile_V_Bc 循环的 4 轮计算累加到相同的输出片段.
            //
            //                 | warp_KV 0 |
            //     ------------+-----------+
            //     warp_QP 0   |  warp 0   |
            //     warp_QP 1   |  warp 1   |
            //     warp_QP 2   |  warp 2   |
            //     warp_QP 3   |  warp 3   |
            //
            //
            //
            // 每个 warp 覆盖 (16 * 8) * 16 = 16 * 128 个输出.
            // kMmaTileSeqLenP = 4, PV 计算沿 P 行方向分配的线程束组数,取 4,基础行数为 16,
            // kValTileSeqLenP = 1, 每个线程束组沿 P 行方向计算的片段数,取 1,每束处理 16 行,
            // 对应 Br = 16 * kMmaTileSeqLenP * kValTileSeqLenP = 64
            //
            // kMmaTileHeadDimV = 1, PV 计算沿 V 列(头维度)方向分配的线程束组数,取 1,基础列数为 8,
            // kValTileHeadDimV = 16, 每个线程束组沿 V 列方向计算的片段数,取 16,覆盖 8 * 16 = 128 列输出,
            // 对应 kHeadDim = 8 * kMmaTileHeadDimV * kValTileHeadDimV = 128
            //
            // 整个 block 覆盖 Br * kHeadDim = 64 * 128.
            // 行编号相对于当前 Q/O 行分块,列编号为头维度;各 warp 负责不同的 O 行,覆盖全部输出列.
            //
            //                       V / O 对应的头维度列 (D = 128)
            //                 |  0-7  | 8-15  |  ...  |112-119|120-127|
            //     ------------+-------+-------+-------+-------+-------+
            //     O 行   0-15 |   0   |   0   |  ...  |   0   |   0   | warp_QP 0
            //           16-31 |   1   |   1   |  ...  |   1   |   1   | warp_QP 1
            //           32-47 |   2   |   2   |  ...  |   2   |   2   | warp_QP 2
            //           48-63 |   3   |   3   |  ...  |   3   |   3   | warp_QP 3
            //
            // V[Bc,d] 按行存储, 但 NN 矩阵乘法要求 B 操作数按列解释,
#pragma unroll
            for (int j = 0; j < kValTileHeadDimV; ++j) {
                // x2.trans: 每 lane 接收 4 个 half, 前 16 个 lane 提供每行 8 个 half 的地址.
                constexpr int elems = kMmaAtomK * kMmaAtomN / WARP_SIZE;
                const int ld_smem_v_r = tile_V_Bc * kMmaAtomK + lane_id % kMmaAtomK;
                const int ld_smem_v_c = warp_KV * (kMmaAtomN * kValTileHeadDimV) + j * (2 * elems);
                uint32_t ld_smem_v;
                if constexpr (kSwizzleV) {
                    ld_smem_v = smem_V_base_ptr + ((ld_smem_v_c / kMmaAtomK) * Bc * kMmaAtomK + ld_smem_v_r * kMmaAtomK +
                                                   swizzle<kMmaAtomK>(ld_smem_v_r, ld_smem_v_c % kMmaAtomK)) *
                                                      sizeof(half);
                } else {
                    ld_smem_v = smem_V_base_ptr + (ld_smem_v_r * (kHeadDim + kPadV) + ld_smem_v_c) * sizeof(half);
                }
                // ldmatrix.x2.trans: 以转置方式加载 V[Bc,d]
                LDMATRIX_X2_T(R_V[j][0], R_V[j][1], ld_smem_v);
            }

            // 对每个线程,传给 MMA 的四个 A 寄存器依次为:
            // R_S[i][w][0], R_S[i][w][1], R_S[i][w+1][0], R_S[i][w+1][1].
            // 它们分别打包 {a0,a1},{a2,a3},{a4,a5},{a6,a7}:
            // 第 0-7 行: 线程 0-3 持有第 0 行的 {a0,a1} 与 {a4,a5},线程 4-7 持有下一行,依次类推.
            // 第 8-15 行: 使用相同线程分组,分别持有 {a2,a3} 与 {a6,a7}.
            // 当前 m16n8k16 路径的 P 寄存器布局与 A 片段匹配,可直接传给 MMA,无需额外搬运.
#pragma unroll
            for (int i = 0; i < kValTileSeqLenP; ++i) {
#pragma unroll
                for (int j = 0; j < kValTileHeadDimV; ++j) {
                    if constexpr (kMmaAccF32) {
                        HMMA16816F32(R_O[i][j][0],
                                     R_O[i][j][1],
                                     R_O[i][j][2],
                                     R_O[i][j][3],
                                     R_S[i][tile_V_Bc * 2][0],
                                     R_S[i][tile_V_Bc * 2][1],
                                     R_S[i][tile_V_Bc * 2 + 1][0],
                                     R_S[i][tile_V_Bc * 2 + 1][1],
                                     R_V[j][0],
                                     R_V[j][1],
                                     R_O[i][j][0],
                                     R_O[i][j][1],
                                     R_O[i][j][2],
                                     R_O[i][j][3]);
                    } else {
                        const int w = tile_V_Bc * 2;
                        HMMA16816(R_O[i][j][0],
                                  R_O[i][j][1],
                                  R_S[i][w][0],
                                  R_S[i][w][1],
                                  R_S[i][w + 1][0],
                                  R_S[i][w + 1][1],
                                  R_V[j][0],
                                  R_V[j][1],
                                  R_O[i][j][0],
                                  R_O[i][j][1]);
                    }
                }
            }
        }
        __syncthreads();

#pragma unroll
        // 在线重缩放 - O_new = exp(m_old - m_new) * O_old + P@V
        for (int i = 0; i < kValTileSeqLenP; ++i) {
            float block_row_max_new_0 = lane_row_max_new[i][0];
            float block_row_max_new_1 = lane_row_max_new[i][1];
            float block_row_sum_new_0 = lane_row_sum_new[i][0];
            float block_row_sum_new_1 = lane_row_sum_new[i][1];

            float block_row_max_old_0 = lane_block_row_max_old[i][0];
            float block_row_max_old_1 = lane_block_row_max_old[i][1];

            block_row_max_new_0 = max(block_row_max_old_0, block_row_max_new_0);
            block_row_max_new_1 = max(block_row_max_old_1, block_row_max_new_1);

            // 处理首次迭代: m_old = -inf, 此时直接使用 m_new
            block_row_max_old_0 = (tile_K_seqlen > 0 ? block_row_max_old_0 : block_row_max_new_0);
            block_row_max_old_1 = (tile_K_seqlen > 0 ? block_row_max_old_1 : block_row_max_new_1);

            float rescale_o_factor_0 = __expf(block_row_max_old_0 - block_row_max_new_0);
            float rescale_o_factor_1 = __expf(block_row_max_old_1 - block_row_max_new_1);

            // 融合执行 O_old 的重缩放 与 P@V 的累加
#pragma unroll
            for (int j = 0; j < kValTileHeadDimV; ++j) {
                if constexpr (kMmaAccF32) {
                    float* t_fptr_O = reinterpret_cast<float*>(&R_O[i][j][0]);
                    float* t_fptr_D = reinterpret_cast<float*>(&R_D[i][j][0]);
                    t_fptr_D[0] = __fmaf_rn(rescale_o_factor_0, t_fptr_D[0], t_fptr_O[0]);
                    t_fptr_D[1] = __fmaf_rn(rescale_o_factor_0, t_fptr_D[1], t_fptr_O[1]);
                    t_fptr_D[2] = __fmaf_rn(rescale_o_factor_1, t_fptr_D[2], t_fptr_O[2]);
                    t_fptr_D[3] = __fmaf_rn(rescale_o_factor_1, t_fptr_D[3], t_fptr_O[3]);
                } else {
                    float2 t_reg_O_0 = __half22float2(HALF2(R_O[i][j][0]));
                    float2 t_reg_O_1 = __half22float2(HALF2(R_O[i][j][1]));
                    float2 t_reg_D_0 = __half22float2(HALF2(R_D[i][j][0]));
                    float2 t_reg_D_1 = __half22float2(HALF2(R_D[i][j][1]));
                    t_reg_D_0.x = __fmaf_rn(rescale_o_factor_0, t_reg_D_0.x, t_reg_O_0.x);
                    t_reg_D_0.y = __fmaf_rn(rescale_o_factor_0, t_reg_D_0.y, t_reg_O_0.y);
                    t_reg_D_1.x = __fmaf_rn(rescale_o_factor_1, t_reg_D_1.x, t_reg_O_1.x);
                    t_reg_D_1.y = __fmaf_rn(rescale_o_factor_1, t_reg_D_1.y, t_reg_O_1.y);
                    HALF2(R_D[i][j][0]) = __float22half2_rn(t_reg_D_0);
                    HALF2(R_D[i][j][1]) = __float22half2_rn(t_reg_D_1);
                }
            }

            // 更新指数和: l_new = exp(m_old - m_new) * l_old + row_sum(P)
            float block_row_sum_old_0 = lane_block_row_sum_old[i][0];
            float block_row_sum_old_1 = lane_block_row_sum_old[i][1];
            lane_block_row_sum_old[i][0] = __fmaf_rn(rescale_o_factor_0, block_row_sum_old_0, block_row_sum_new_0);
            lane_block_row_sum_old[i][1] = __fmaf_rn(rescale_o_factor_1, block_row_sum_old_1, block_row_sum_new_1);

            // 更新累计行最大值 m
            lane_block_row_max_old[i][0] = block_row_max_new_0;
            lane_block_row_max_old[i][1] = block_row_max_new_1;
        }

        // 进入下一轮迭代前, 等待下一个 K 分块写入共享内存
        if constexpr (kStagesK > 1) {
            if ((tile_K_seqlen + 1) < Tc) {
                CP_ASYNC_WAIT_GROUP(0);
            }
            __syncthreads();
        }
    }
    __syncthreads();

#pragma unroll
    // 最终归一化 - O_final = (1/l_final) * O_final
    for (int i = 0; i < kValTileSeqLenP; ++i) {
        float rescale_factor_0 = __frcp_rn(lane_block_row_sum_old[i][0]);
        float rescale_factor_1 = __frcp_rn(lane_block_row_sum_old[i][1]);
#pragma unroll
        for (int j = 0; j < kValTileHeadDimV; ++j) {
            if constexpr (kMmaAccF32) {
                float* t_fptr_D = reinterpret_cast<float*>(&R_D[i][j][0]);
                half* t_hptr_D = reinterpret_cast<half*>(&R_D[i][j][0]);
                // 将 4 个 FP32 结果转为 half, 原地打包到 R_D[i][j][0:2] 中.
                t_hptr_D[0] = __float2half_rn(rescale_factor_0 * t_fptr_D[0]);
                t_hptr_D[1] = __float2half_rn(rescale_factor_0 * t_fptr_D[1]);
                t_hptr_D[2] = __float2half_rn(rescale_factor_1 * t_fptr_D[2]);
                t_hptr_D[3] = __float2half_rn(rescale_factor_1 * t_fptr_D[3]);
            } else {
                float2 t_reg_D_0 = __half22float2(HALF2(R_D[i][j][0]));
                float2 t_reg_D_1 = __half22float2(HALF2(R_D[i][j][1]));
                t_reg_D_0.x = rescale_factor_0 * t_reg_D_0.x;
                t_reg_D_0.y = rescale_factor_0 * t_reg_D_0.y;
                t_reg_D_1.x = rescale_factor_1 * t_reg_D_1.x;
                t_reg_D_1.y = rescale_factor_1 * t_reg_D_1.y;
                HALF2(R_D[i][j][0]) = __float22half2_rn(t_reg_D_0);
                HALF2(R_D[i][j][1]) = __float22half2_rn(t_reg_D_1);
            }
        }
    }

    // 输出收尾, 通过线程束内交换拼接数据, 再以 128 位向量写回
    // 每组 4 个 lane 的数据由组内首个 lane (0,4,8,...,28) 收集,
    // 再由这些 lane 用 LDST128BITS 分别写回两组数据, 每组 16 字节.
#pragma unroll
    for (int i = 0; i < kValTileSeqLenP; ++i) {
#pragma unroll
        for (int j = 0; j < kValTileHeadDimV; ++j) {
            uint32_t R_Z[2][4];
            // [0] 和 [1] 各含两个 half, 已包含原来 [0]~[3] 的全部结果.
            R_Z[0][0] = R_D[i][j][0];
            R_Z[1][0] = R_D[i][j][1];
            R_Z[0][1] = __shfl_sync(0xffffffff, R_D[i][j][0], lane_id + 1, 4);
            R_Z[0][2] = __shfl_sync(0xffffffff, R_D[i][j][0], lane_id + 2, 4);
            R_Z[0][3] = __shfl_sync(0xffffffff, R_D[i][j][0], lane_id + 3, 4);
            R_Z[1][1] = __shfl_sync(0xffffffff, R_D[i][j][1], lane_id + 1, 4);
            R_Z[1][2] = __shfl_sync(0xffffffff, R_D[i][j][1], lane_id + 2, 4);
            R_Z[1][3] = __shfl_sync(0xffffffff, R_D[i][j][1], lane_id + 3, 4);

            // st.global.v4.f32: 以 128 位向量写回, 合并 4 个线程各提供的 32 位数据
            if (lane_id % 4 == 0) {
                // 每 lane 提供 4 个 half; 每 4 个 lane 选首 lane 写回两行各 8 个 half.
                constexpr int elems = kMmaAtomM * kMmaAtomN / WARP_SIZE;
                const int st_gmem_o_r = q_tile_id * Br + warp_QP * (kMmaAtomM * kValTileSeqLenP) + i * kMmaAtomM + lane_id / 4;
                const int st_gmem_o_c = warp_KV * (kMmaAtomN * kValTileHeadDimV) + j * (2 * elems);
                half* o_start = O + head_offset;
                // LDST128BITS = reinterpret_cast<float4*>;第二组输出行相差 8.
                half* st_gmem_o = o_start + st_gmem_o_r * kHeadDim + st_gmem_o_c;
                LDST128BITS(st_gmem_o[0]) = LDST128BITS(R_Z[0][0]);
                LDST128BITS(st_gmem_o[(kMmaAtomM / 2) * kHeadDim]) = LDST128BITS(R_Z[1][0]);
            }
        }
    }
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        exit(1);
    }
}
static uint32_t random_state = 1;
static uint32_t random_u32() {
    random_state = random_state * 1664525u + 1013904223u;
    return random_state;
}
extern "C" void fa2_fill_inputs(void* q_, void* k_, void* v_, size_t count, uint32_t seed) {
    random_state = seed;
    half* ptrs[3] = {(half*)q_, (half*)k_, (half*)v_};
    for (int t = 0; t < 3; ++t)
        for (size_t i = 0; i < count; ++i) {
            // 生成 [-1, 1] 范围内,步长为 0.001 的随机数,再转换为 FP16.
            float x = (int(random_u32() % 2001) - 1000) / 1000.f;
            ptrs[t][i] = __float2half_rn(x);
        }
}
extern "C" uint64_t fa2_input_hash(const void* q, const void* k, const void* v, size_t count) {
    uint64_t hash = 14695981039346656037ull;
    const uint8_t* ptrs[3] = {(const uint8_t*)q, (const uint8_t*)k, (const uint8_t*)v};
    for (int t = 0; t < 3; ++t)
        for (size_t i = 0; i < count * sizeof(half); ++i) {
            hash ^= ptrs[t][i];
            hash *= 1099511628211ull;
        }
    return hash;
}
static float median5(float* x) {
    float copy[5];
    memcpy(copy, x, sizeof(copy));
    std::sort(copy, copy + 5);
    return copy[2];
}
#ifndef FA2_LIBRARY
static int query_row(int sample, int samples, int N) { return samples == N ? sample : sample * (N - 1) / (samples - 1); }
static void cpu_reference(const half* q, const half* k, const half* v, float* ref, int B, int H, int N, int D, int samples) {
    float* scores = (float*)malloc(size_t(N) * sizeof(float));
    if (!scores) {
        fprintf(stderr, "malloc failed\n");
        exit(1);
    }
    float scale = 1.f / sqrtf(float(D));
    for (int bh = 0; bh < B * H; ++bh)
        for (int sample = 0; sample < samples; ++sample) {
            const half* qp = q + (size_t(bh) * N + query_row(sample, samples, N)) * D;
            const half* kp = k + size_t(bh) * N * D;
            const half* vp = v + size_t(bh) * N * D;
            float maximum = -INFINITY;
            for (int j = 0; j < N; ++j) {
                float dot = 0;
                for (int d = 0; d < D; ++d) dot = fmaf(__half2float(qp[d]), __half2float(kp[size_t(j) * D + d]), dot);
                scores[j] = dot * scale;
                maximum = fmaxf(maximum, scores[j]);
            }
            double sum = 0;
            for (int j = 0; j < N; ++j) {
                scores[j] = expf(scores[j] - maximum);
                sum += scores[j];
            }
            for (int d = 0; d < D; ++d) {
                double output = 0;
                for (int j = 0; j < N; ++j) output += double(scores[j]) * __half2float(vp[size_t(j) * D + d]);
                ref[(size_t(bh) * samples + sample) * D + d] = float(output / sum);
            }
        }
    free(scores);
}
template <int D, int S>  // S 表示流水线 stage 数
static void run_stage(half* q,
                      half* k,
                      half* v,
                      half* o,
                      half* host_o,
                      const float* ref,
                      int B,
                      int H,  // Q 与 K/V 的注意力头数相同
                      int N,  // Q 与 K/V 的序列长度相同
                      int samples,
                      uint64_t hash) {
    size_t count = size_t(B) * H * N * D, bytes = count * sizeof(half);
    constexpr int stage = S;
    // Br=Bc=64;Q,K 的多级缓冲,V 各占独立空间,不需要用于交换 P 的共享内存缓冲区.
    // stage=2,pad=8,D=128 时分配 68 KiB;MMA 和累计输出使用 FP32.
    constexpr int dynamic_smem = (64 * (D + 8) + (S + 1) * 64 * (D + 8)) * sizeof(half);
    // 为当前实例申请所需动态共享内存上限.
    check(cudaFuncSetAttribute(flash_attn_mma_stages_split_q<D, 16, 8, 16, 1, 4, 1, 4, 1, 1, 8, 1, D / 8, S, 8, 8, 8>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dynamic_smem));
    check(cudaMemset(o, 0xff, bytes));
    flash_attn_mma_stages_split_q<D, 16, 8, 16, 1, 4, 1, 4, 1, 1, 8, 1, D / 8, S, 8, 8, 8>
        <<<dim3(N / 64, B * H), 128, dynamic_smem>>>(q, k, v, o, N, H);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host_o, o, bytes, cudaMemcpyDeviceToHost));
    int errors = 0;
    size_t nonfinite = 0, checked = 0;
    float max_error = 0;
    double diff2 = 0, ref2 = 0;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(__half2float(host_o[i]))) ++nonfinite;
    for (int bh = 0; bh < B * H; ++bh)
        for (int s = 0; s < samples; ++s)
            for (int d = 0; d < D; ++d) {
                float expected = ref[(size_t(bh) * samples + s) * D + d];
                float actual = __half2float(host_o[(size_t(bh) * N + query_row(s, samples, N)) * D + d]);
                float error = fabsf(actual - expected);
                max_error = fmaxf(max_error, error);
                diff2 += double(actual - expected) * (actual - expected);
                ref2 += double(expected) * expected;
                if (!std::isfinite(actual) || error > 0.005f + 0.01f * fabsf(expected)) ++errors;
                ++checked;
            }
    printf("stage=%d correctness=%s errors=%d nonfinite=%zu cpu_elements=%zu max_abs_error=%g rel_l2=%g\n",
           stage,
           (errors || nonfinite) ? "FAIL" : "PASS",
           errors,
           nonfinite,
           checked,
           max_error,
           sqrt(diff2 / ref2));
    if (errors || nonfinite) exit(2);
    float times[5];
    for (int i = 0; i < 5; ++i) {
        flash_attn_mma_stages_split_q<D, 16, 8, 16, 1, 4, 1, 4, 1, 1, 8, 1, D / 8, S, 8, 8, 8>
            <<<dim3(N / 64, B * H), 128, dynamic_smem>>>(q, k, v, o, N, H);
    }
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int round = 0; round < 5; ++round) {
        check(cudaEventRecord(start));
        for (int i = 0; i < 20; ++i) {
            flash_attn_mma_stages_split_q<D, 16, 8, 16, 1, 4, 1, 4, 1, 1, 8, 1, D / 8, S, 8, 8, 8>
                <<<dim3(N / 64, B * H), 128, dynamic_smem>>>(q, k, v, o, N, H);
        }
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        check(cudaGetLastError());
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        times[round] = ms / 20;
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    for (int i = 0; i < 5; ++i) printf("stage=%d round=%d kernel_avg_us=%.3f\n", stage, i, times[i] * 1000);
    cudaFuncAttributes attributes;
    check(cudaFuncGetAttributes(&attributes, flash_attn_mma_stages_split_q<D, 16, 8, 16, 1, 4, 1, 4, 1, 1, 8, 1, D / 8, S, 8, 8, 8>));
    int blocks;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
                                                        flash_attn_mma_stages_split_q<D, 16, 8, 16, 1, 4, 1, 4, 1, 1, 8, 1, D / 8, S, 8, 8, 8>,
                                                        128,
                                                        dynamic_smem));
    printf(
        "RESULT "
        "{\"B\":%d,\"H\":%d,\"N\":%d,\"D\":%d,\"stage\":%d,\"event_ms\":%.9g,\"correct\":true,\"max_abs\":%.9g,\"rel_"
        "l2\":%.9g,\"registers\":%d,\"static_smem\":%d,\"dynamic_smem\":%d,\"max_blocks_per_sm\":%d,\"input_hash\":\"%"
        "016llx\"}\n",
        B,
        H,
        N,
        D,
        stage,
        median5(times),
        max_error,
        sqrt(diff2 / ref2),
        attributes.numRegs,
        int(attributes.sharedSizeBytes),
        dynamic_smem,
        blocks,
        (unsigned long long)hash);
}

int main(int argc, char** argv) {
    if (argc < 5 || argc > 8) {
        fprintf(stderr, "Usage: %s B H N D [device=0] [stage=0:both,1,2] [seed=1]\n", argv[0]);
        return 1;
    }
    int B = atoi(argv[1]), H = atoi(argv[2]), N = atoi(argv[3]), D = atoi(argv[4]);
    int device = argc > 5 ? atoi(argv[5]) : 0, stage = argc > 6 ? atoi(argv[6]) : 0;
    uint32_t seed = argc > 7 ? uint32_t(strtoul(argv[7], nullptr, 10)) : 1;
    if (B < 1 || H < 1 || N < 64 || N % 64 || (D != 64 && D != 128) || stage < 0 || stage > 2) {
        fprintf(stderr, "Require B,H>0, N>=64 multiple of 64, D=64/128, stage=0/1/2\n");
        return 1;
    }
    size_t count = size_t(B) * H * N * D;
    if (count > size_t(INT_MAX)) {
        fprintf(stderr, "Input exceeds kernel's 32-bit indexing\n");
        return 1;
    }
    check(cudaSetDevice(device));
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, device));
    if (prop.major < 8) {
        fprintf(stderr, "Requires sm_80+\n");
        return 1;
    }
    size_t bytes = count * sizeof(half);
    half *q = (half*)malloc(bytes), *k = (half*)malloc(bytes), *v = (half*)malloc(bytes), *out = (half*)malloc(bytes);
    // 每个批次和注意力头:N == 256 时检查全部行,否则均匀选取 8 行(含首尾).
    int samples = N == 256 ? N : 8;
    float* ref = (float*)malloc(size_t(B) * H * samples * D * sizeof(float));
    if (!q || !k || !v || !out || !ref) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }
    fa2_fill_inputs(q, k, v, count, seed);
    uint64_t hash = fa2_input_hash(q, k, v, count);
    printf("device=%d name=%s cc=%d%d B=%d H=%d N=%d D=%d dtype=fp16 seed=%u input_hash=%016llx\n",
           device,
           prop.name,
           prop.major,
           prop.minor,
           B,
           H,
           N,
           D,
           seed,
           (unsigned long long)hash);
    half *dq, *dk, *dv, *dout;
    check(cudaMalloc(&dq, bytes));
    check(cudaMalloc(&dk, bytes));
    check(cudaMalloc(&dv, bytes));
    check(cudaMalloc(&dout, bytes));
    check(cudaMemcpy(dq, q, bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dk, k, bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dv, v, bytes, cudaMemcpyHostToDevice));
    cpu_reference(q, k, v, ref, B, H, N, D, samples);
    if (D == 64) {
        if (stage == 0 || stage == 1) run_stage<64, 1>(dq, dk, dv, dout, out, ref, B, H, N, samples, hash);
        if (stage == 0 || stage == 2) run_stage<64, 2>(dq, dk, dv, dout, out, ref, B, H, N, samples, hash);
    } else {
        if (stage == 0 || stage == 1) run_stage<128, 1>(dq, dk, dv, dout, out, ref, B, H, N, samples, hash);
        if (stage == 0 || stage == 2) run_stage<128, 2>(dq, dk, dv, dout, out, ref, B, H, N, samples, hash);
    }
    check(cudaFree(dq));
    check(cudaFree(dk));
    check(cudaFree(dv));
    check(cudaFree(dout));
    free(q);
    free(k);
    free(v);
    free(out);
    free(ref);
    return 0;
}
#endif
