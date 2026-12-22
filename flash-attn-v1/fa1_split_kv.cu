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

template <typename T, const int kWarpSize = WARP_SIZE>
DEVICE_INLINE T warp_reduce_sum(T val) {
#pragma unroll
    for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, kWarpSize);
    }
    return val;
}

template <typename T, const int kWarpSize = WARP_SIZE>
DEVICE_INLINE T warp_reduce_max(T val) {
#pragma unroll
    for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
        val = max(val, __shfl_xor_sync(0xffffffff, val, mask, kWarpSize));
    }
    return val;
}

template <typename T, int M, const int N, const int K = 2>
DEVICE_INLINE void fill_3D_regs(T (&R)[M][N][K], T val) {
#pragma unroll
    for (int i = 0; i < M; ++i) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                R[i][j][k] = val;
            }
        }
    }
}

template <typename T, int M, const int N = 2>
DEVICE_INLINE void fill_2D_regs(T (&R)[M][N], T val) {
#pragma unroll
    for (int i = 0; i < M; ++i) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            R[i][j] = val;
        }
    }
}

/*
 * block 间并行: 按 batch, head 和 Q 行块划分任务.
 * 每个 block 负责 Br = 64 行 Q, 循环遍历全部 K/V tile, 独立计算对应的 64 行输出.
 *
 * block 内分工: 8 个 warp 按 2 组 Q 行和 4 组列排列.
 * QK 阶段采用 warp 层面的 split-KV: 不同 warp 处理不同的 K 行, 对应分数矩阵 S 的不同列.
 * 例如 warp 0, 2, 4, 6 处理相同的前 32 行 Q, 分别计算当前 S tile 的 4 个 16 列分块.
 * 每行的 max 和指数和需要跨这 4 个 warp 合并; 这里没有将 K/V 拆给多个 block 再归约.
 *
 * PV 阶段: 将未归一化的 P 写入 SMem, 供各 warp 交换数据并按 MMA 输入布局重新加载.
 * warp 0, 2, 4, 6 分别负责前 32 行输出的 4 个特征列分块, 每个 warp 都遍历 P 的全部 Bc 列.
 * D = 128 时, 每个 warp 计算 32 * 32 个输出值; warp 1, 3, 5, 7 负责后 32 行.
 *
 * online softmax: 每轮处理 Bc = 64 个 K/V 位置, 更新同一批 Q 行的累计最大值 m, 指数和 l 以及输出分子 out.
 * 最大值变化时, 用 alpha = exp(m_old - m_new) 缩放历史贡献,
 * 再累加当前 tile 的指数和与 P @ V. 遍历完所有 K/V tile 后, 最后计算 O = out / l.
 *
 * FA1 的 warp 0,2,4,6 为例,它们都负责前 32 行 Q:
 * split_kv 的核心思想:
 * 1. 计算 S 时:每个 warp 处理 16 行 K,得到一个 S[32,16],四个 warp 合起来覆盖 S[32,64].
 * 2. 计算 softmax 时:跨这四个 warp 合并同一行的最大值和指数和,配合在线 softmax 更新累计的 m,l.
 * 3. 交换 P 时:各 warp 把自己的 P[32,16] 写入 SMem_P,拼成完整的 P[32,64].
 * 4. 计算 PV 时:各 warp 读取这完整的 64 列 P, 但只读取 V 的一部分列,计算 O 中对应的那些列
 * V[64,128] = [V0[64,32] | V1[64,32] | V2[64,32] | V3[64,32]]
 * warp 0:P[32,64] * V0[64,32] -> O 的列   0~31
 * warp 2:P[32,64] * V1[64,32] -> O 的列  32~63
 * warp 4:P[32,64] * V2[64,32] -> O 的列  64~95
 * warp 6:P[32,64] * V3[64,32] -> O 的列  96~127
 */



template <const int kHeadDim,           // 每个 head 的维度,本程序支持 64,128
          const int kMmaAtomM,          // MMA 指令的 M 维度,取 16
          const int kMmaAtomN,          // MMA 指令的 N 维度,取 8
          const int kMmaAtomK,          // MMA 指令的归约维度 K,取 16
          const int kMmaTileSeqLenQ,    // QK 的行方向分配 2 组 warp,基础行数为 16 * 2 = 32
                                        // Q @ K^T = [Br(M),d(K)] @ [d(K),Bc(N)]
          const int kMmaTileSeqLenK,    // QK 的列方向分配 4 组 warp,基础列数为 8 * 4 = 32
                                        // Q @ K^T = [Br(M), d(K)] @ [d(K), Bc(N)]
          const int kMmaTileSeqLenP,    // PV 的行方向分配 2 组 warp,基础行数为 16 * 2 = 32
                                        // =[Br(M), Bc(K)] @ [Bc(K), d(N)]
          const int kMmaTileHeadDimV,   // PV 的列方向分配 4 组 warp,基础列数为 8 * 4 = 32
                                        // =[Br(M), Bc(K)] @ [Bc(K), d(N)]
          const int kWarpTileSeqLenQ,   // 每个 warp 沿 Q 行方向处理 2 个片段,Br = 32 * 2 = 64
          const int kWarpTileSeqLenK,   // 每个 warp 沿 K 行方向处理 2 个片段,Bc = 32 * 2 = 64
          const int kWarpTileSeqLenP,   // 每个 warp 沿输出行方向处理 2 个片段,Br = 32 * 2 = 64
          const int kWarpTileHeadDimV,  // 每个 warp 沿输出列方向处理 D / 32 个片段
                                        // D = 64 时取 2,D = 128 时取 4
          const int kStage,
          const int kPad>
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK)
    flash_attn_mma_stages_split_kv_kernel(half* Q, half* K, half* V, half* O, int QKV_seqlen, int QKV_head) {
    // Q: [B,H,N,D] K: [B,H,N,D] V: [B,H,N,D] O: [B,H,N,D]
    // NT 左矩阵不转置, 右矩阵转置, NN 左右矩阵都不转置
    // 矩阵乘法布局:Q[Br,D] @ K^T[D,Bc] 使用 NT;P[Br,Bc] @ V[Bc,D] 使用 NN.
    // K[Bc,D] 按行存储,也可视为按列存储的 K^T[D,Bc],无需显式转置整个矩阵.
    static_assert(kMmaAtomM == 16 && kMmaAtomN == 8 && kMmaAtomK == 16);  // m16n8k16
    static_assert(kMmaTileSeqLenQ == 2 && kMmaTileSeqLenK == 4);          // Q @ K^T
    static_assert(kMmaTileSeqLenP == 2 && kMmaTileHeadDimV == 4);         // P @ V
    static_assert(kWarpTileSeqLenQ == 2 && kWarpTileSeqLenK == 2);        // Q @ K^T
    // kWarpTileHeadDimV = D / 32;例如 D = 64 时为 2,D = 128 时为 4.
    static_assert(kWarpTileSeqLenP == 2 && kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV)));  // P @ V
    static_assert(kStage > 0 && kStage < 3);                                                                   // 1,2
    static_assert(kPad >= 0 && kPad % 8 == 0);                                                                 // 0,8,16
    constexpr int Br = kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ;                                         // 16 * 2 * 2 = 64
    constexpr int Bc = kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK;                                         // 8 * 4 * 2 = 64
    constexpr int kNumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;                                 // 32 * 2 * 4 = 256 个线程

    // 启动网格为 (ceil(N / Br), B * H, 1),分别对应 Q 行块,batch/head 组合和固定的第三维.
    const int batch = blockIdx.y / QKV_head;  // 当前 batch 的编号
    const int head = blockIdx.y % QKV_head;   // 当前 head 的编号
    const int q_tile_id = blockIdx.x;         // 当前 Q 行块的编号,范围为 [0, ceil(N / Br))
    const int tid = threadIdx.x;              // 线程在 block 内的编号
    const int warp = tid / WARP_SIZE;         // warp 在 block 内的编号,范围为 0~7
    const int lane = tid % WARP_SIZE;         // 0~31
    const int warp_QP = warp % 2;             // 0,1
    const int warp_KV = warp / 2;             // 0,1,2,3

    const int head_offset = ((batch * QKV_head * QKV_seqlen * kHeadDim) + (head * QKV_seqlen * kHeadDim));
    // 当前 batch/head 的 Q,K,V,O 起始指针;后续指针偏移以 half 元素计数.
    const half* q_start = Q + head_offset;
    const half* k_start = K + head_offset;
    const half* v_start = V + head_offset;
    half* o_start = O + head_offset;

    if (q_tile_id * Br + (tid * (Br * kHeadDim / kNumThreads)) / kHeadDim >= QKV_seqlen) return;

    extern __shared__ half smem[];
    constexpr int q_size = Br * (kHeadDim + kPad);
    constexpr int kv_size = Bc * (kHeadDim + kPad);

    half* Q_tile_smem = smem;
    half* K_tile_smem = Q_tile_smem + q_size;
    half* V_tile_smem = K_tile_smem + kStage * kv_size;
    half* S_tile_smem = V_tile_smem + kv_size;

    // PTX 的 shared memory 地址以字节计数,每个缓冲区的基址只转换一次.
    uint32_t smem_Q_base_ptr = __cvta_generic_to_shared(Q_tile_smem);
    uint32_t smem_K_base_ptr = __cvta_generic_to_shared(K_tile_smem);
    uint32_t smem_V_base_ptr = __cvta_generic_to_shared(V_tile_smem);
    uint32_t smem_S_base_ptr = __cvta_generic_to_shared(S_tile_smem);

    __shared__ float smax[Br][kMmaTileSeqLenK + 1];
    __shared__ float ssum[Br][kMmaTileSeqLenK + 1];

    // 将 Q 从 GMem 搬到 SMem;D = 128 时共 64 * 128 个 FP16,每线程负责 32 个.
    // 每线程搬运 32 个连续 FP16;每条 cp.async 搬运 16 字节,即 8 个 FP16.
    {
        constexpr int elems = Br * kHeadDim / kNumThreads;
        const int ld_gmem_q_r = q_tile_id * Br + tid * elems / kHeadDim;
        const int ld_gmem_q_c = tid * elems % kHeadDim;
        const int st_smem_q_r = tid * elems / kHeadDim;
        const int st_smem_q_c = tid * elems % kHeadDim;
        const half* ld_gmem_q = q_start + (ld_gmem_q_r * kHeadDim + ld_gmem_q_c);
        uint32_t st_smem_q = smem_Q_base_ptr + (st_smem_q_r * (kHeadDim + kPad) + st_smem_q_c) * sizeof(half);
#pragma unroll
        for (int i = 0; i < elems; i += 8) {
            CP_ASYNC_CG(st_smem_q + i * sizeof(half), ld_gmem_q + i, 16);
        }
        CP_ASYNC_COMMIT_GROUP();
    }

    // 将 K 从 GMem 搬到 SMem;D = 128 时每个 tile 有 64 * 128 个 FP16,每线程负责 32 个.
    // 每线程搬运 32 个连续 FP16;每条 cp.async 搬运 16 字节,即 8 个 FP16.
    // K 的 SMem 分配 kStage 个 slot;初始化先填充 kStage - 1 个,stage = 2 时只预加载 K[0].
    if constexpr (kStage > 1) {
#pragma unroll
        for (int stage = 0; stage < (kStage - 1); ++stage) {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_k_r = stage * Bc + tid * elems / kHeadDim;
            const int ld_gmem_k_c = tid * elems % kHeadDim;
            const int st_smem_k_r = tid * elems / kHeadDim;
            const int st_smem_k_c = tid * elems % kHeadDim;
            const half* ld_gmem_k = k_start + (ld_gmem_k_r * kHeadDim + ld_gmem_k_c);
            uint32_t st_smem_k = smem_K_base_ptr + (stage * kv_size + st_smem_k_r * (kHeadDim + kPad) + st_smem_k_c) * sizeof(half);
#pragma unroll
            for (int i = 0; i < elems; i += 8) {
                CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
            }
            CP_ASYNC_COMMIT_GROUP();
        }
    }

    if constexpr (kStage > 1) {
        CP_ASYNC_WAIT_GROUP(kStage - 2);
        __syncthreads();
    }

    // 每次处理 Bc 个 K/V 序列位置,共迭代 Tc 次;所有轮次更新同一批 Q 行的输出.
    const int Tc = div_ceil(QKV_seqlen, Bc);

    // 以下寄存器跨 K/V tile 保留:累计行最大值 m,累计指数和 l,尚未归一化的输出分子 out.
    float row_max[kWarpTileSeqLenQ][2];
    float row_sum[kWarpTileSeqLenQ][2];
    uint32_t out[kWarpTileSeqLenP][kWarpTileHeadDimV][2];
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(row_max, -INFINITY);
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(row_sum, 0.0f);
    fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, 2>(out, 0);

#pragma unroll 1
    for (int tile = 0; tile < Tc; ++tile) {
        int slot = (tile) % kStage;

        int next_slot = (tile + (kStage - 1)) % kStage;

        // stage = 2 时,当前 K 已提前就绪;先搬运当前 V,再预取下一块 K 到空闲 slot.
        // V 只有一个 SMem 缓冲区,K 使用两个 slot 交替读写,搬运与当前 QK 计算重叠.
        if constexpr (kStage > 1) {
            {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_v_r = tile * Bc + tid * elems / kHeadDim;
                const int ld_gmem_v_c = tid * elems % kHeadDim;
                const int st_smem_v_r = tid * elems / kHeadDim;
                const int st_smem_v_c = tid * elems % kHeadDim;
                const half* ld_gmem_v = v_start + (ld_gmem_v_r * kHeadDim + ld_gmem_v_c);
                uint32_t st_smem_v = smem_V_base_ptr + (st_smem_v_r * (kHeadDim + kPad) + st_smem_v_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
                }
                CP_ASYNC_COMMIT_GROUP();
            }

            if ((tile + 1) < Tc) {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_k_r = (tile + 1) * Bc + tid * elems / kHeadDim;
                const int ld_gmem_k_c = tid * elems % kHeadDim;
                const int st_smem_k_r = tid * elems / kHeadDim;
                const int st_smem_k_c = tid * elems % kHeadDim;
                const half* ld_gmem_k = k_start + (ld_gmem_k_r * kHeadDim + ld_gmem_k_c);
                uint32_t st_smem_k = smem_K_base_ptr + (next_slot * kv_size + st_smem_k_r * (kHeadDim + kPad) + st_smem_k_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                }
                CP_ASYNC_COMMIT_GROUP();
            }
        }
        // stage = 1 时,依次搬运当前 K,当前 V;先等 K 就绪,再开始 QK 计算.
        else {
            {
                // 将 K 从 GMem 搬到 SMem;D = 128 时每个 tile 有 64 * 128 个 FP16,每线程负责 32 个.
                // 每线程搬运 elems 个连续 FP16;每条 cp.async 搬运 16 字节,即 8 个 FP16.
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_k_r = tile * Bc + tid * elems / kHeadDim;
                const int ld_gmem_k_c = tid * elems % kHeadDim;
                const int st_smem_k_r = tid * elems / kHeadDim;
                const int st_smem_k_c = tid * elems % kHeadDim;
                const half* ld_gmem_k = k_start + (ld_gmem_k_r * kHeadDim + ld_gmem_k_c);
                uint32_t st_smem_k = smem_K_base_ptr + (slot * kv_size + st_smem_k_r * (kHeadDim + kPad) + st_smem_k_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                }
                CP_ASYNC_COMMIT_GROUP();
            }

            {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_v_r = tile * Bc + tid * elems / kHeadDim;
                const int ld_gmem_v_c = tid * elems % kHeadDim;
                const int st_smem_v_r = tid * elems / kHeadDim;
                const int st_smem_v_c = tid * elems % kHeadDim;
                const half* ld_gmem_v = v_start + (ld_gmem_v_r * kHeadDim + ld_gmem_v_c);
                uint32_t st_smem_v = smem_V_base_ptr + (st_smem_v_r * (kHeadDim + kPad) + st_smem_v_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
                }
                CP_ASYNC_COMMIT_GROUP();
            }

            CP_ASYNC_WAIT_GROUP(1);
            __syncthreads();
        }

        // 依次计算 QK,online softmax,并将未归一化的 P 写入 SMem;rs 只在此作用域内保留.
        {
            uint32_t rs[kWarpTileSeqLenQ][kWarpTileSeqLenK][2];
            fill_3D_regs<uint32_t, kWarpTileSeqLenQ, kWarpTileSeqLenK, 2>(rs, 0);
#pragma unroll
            // 每次沿 head 维度累加 16 维,共迭代 Dqk / 16 次,得到完整点积分数.
            for (int kd = 0; kd < (kHeadDim / kMmaAtomK); ++kd) {
                uint32_t rq[kWarpTileSeqLenQ][4];
                uint32_t rk[kWarpTileSeqLenK][2];

                // Q @ K^T:8 个 warp 按 2 组 query 行,4 组 key 列排列.
                // 每条 MMA 指令产生 16 * 8 个分数,归约维度 K = 16.
                //
                // 未展开 warp 内分块时,每个 warp 计算一个 16 * 8 片段,整体覆盖 32 * 32 个分数.
                //
                //                 | warp_KV 0 | warp_KV 1 | warp_KV 2 | warp_KV 3 |
                //     ------------+-----------+-----------+-----------+-----------+
                //     warp_QP 0   |  warp 0   |  warp 2   |  warp 4   |  warp 6   |
                //     warp_QP 1   |  warp 1   |  warp 3   |  warp 5   |  warp 7   |
                //
                // 展开 warp 内分块后,每个 warp 覆盖 (16 * 2) * (8 * 2) = 32 * 16 个分数.
                // kWarpTileSeqLenQ = 2,kWarpTileSeqLenK = 2,整个 block 覆盖 64 * 64 个分数.
                // 下图每个数字代表一个 16 * 8 的分数片段,数字为负责该片段的 warp 编号.
                //
                //                         K 对应的分数列
                //                 |   0-15  |  16-31  |  32-47  |  48-63  |
                //     ------------+---------+---------+---------+---------+
                //     Q 行   0-15 |  0   0  |  2   2  |  4   4  |  6   6  | warp_QP 0
                //           16-31 |  0   0  |  2   2  |  4   4  |  6   6  | warp_QP 0
                //     ------------+---------+---------+---------+---------+
                //           32-47 |  1   1  |  3   3  |  5   5  |  7   7  | warp_QP 1
                //           48-63 |  1   1  |  3   3  |  5   5  |  7   7  | warp_QP 1
                //
                // 启动网格:(ceil(N / Br), batch_num * head_num, 1).
#pragma unroll
                for (int i = 0; i < kWarpTileSeqLenQ; ++i) {
                    // 每个线程提供一个地址,指向连续的 8 个 FP16
                    // 一个 warp 提供 32 段地址,每段对应 8 个 FP16,共覆盖 16 * 16 的矩阵.
                    constexpr int elems = kMmaAtomM * kMmaAtomK / WARP_SIZE;
                    const int ld_smem_q_r = warp_QP * (kMmaAtomM * kWarpTileSeqLenQ) + i * kMmaAtomM + lane % kMmaAtomM;
                    const int ld_smem_q_c = kd * kMmaAtomK + (lane / kMmaAtomM) * elems;
                    uint32_t ld_smem_q = smem_Q_base_ptr + (ld_smem_q_r * (kHeadDim + kPad) + ld_smem_q_c) * sizeof(half);
                    LDMATRIX_X4(rq[i][0], rq[i][1], rq[i][2], rq[i][3], ld_smem_q);
                }

#pragma unroll
                for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                    // x2: 每 lane 接收 4 个 half, 前 16 个 lane 各提供 8 个 half 的地址.
                    constexpr int elems = kMmaAtomN * kMmaAtomK / WARP_SIZE;
                    const int ld_smem_k_r = warp_KV * (kMmaAtomN * kWarpTileSeqLenK) + j * kMmaAtomN + lane % kMmaAtomN;
                    const int ld_smem_k_c = kd * kMmaAtomK + (lane / kMmaAtomN) * (2 * elems);
                    uint32_t ld_smem_k = smem_K_base_ptr + (slot * kv_size + ld_smem_k_r * (kHeadDim + kPad) + ld_smem_k_c) * sizeof(half);
                    LDMATRIX_X2(rk[j][0], rk[j][1], ld_smem_k);
                }

#pragma unroll
                for (int i = 0; i < kWarpTileSeqLenQ; ++i) {
#pragma unroll
                    for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                        HMMA16816(rs[i][j][0], rs[i][j][1], rq[i][0], rq[i][1], rq[i][2], rq[i][3], rk[j][0], rk[j][1], rs[i][j][0], rs[i][j][1]);
                    }
                }
            }
            __syncthreads();

            // 求当前 tile 的行最大值:每行包含 Bc = 64 个完整点积分数,先乘 1 / sqrt(D).
            // 每个线程先对自己的分数求 max,再由连续 4 个 lane 合并该 warp 负责的 16 列.
            // local_max[0] 和 local_max[1] 对应两行,后者的行号比前者大 8.
            const float scale = 1.0f / sqrt((float)kHeadDim);
#pragma unroll
            for (int i = 0; i < kWarpTileSeqLenQ; ++i) {
                float local_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                    float2 score0 = __half22float2(HALF2(rs[i][j][0]));
                    float2 score1 = __half22float2(HALF2(rs[i][j][1]));

                    float max0 = max(score0.x, score0.y) * scale;
                    float max1 = max(score1.x, score1.y) * scale;
                    local_max[0] = max(local_max[0], max0);
                    local_max[1] = max(local_max[1], max1);
                }

                local_max[0] = warp_reduce_max<float, 4>(local_max[0]);

                local_max[1] = warp_reduce_max<float, 4>(local_max[1]);

                if (lane % 4 == 0) {
                    smax[warp_QP * 32 + i * 16 + 0 * 8 + (lane / 4)][warp_KV] = local_max[0];
                    smax[warp_QP * 32 + i * 16 + 1 * 8 + (lane / 4)][warp_KV] = local_max[1];
                }
            }
            __syncthreads();

            // 合并 4 个 KV warp 的部分最大值,得到当前 tile 每行完整 Bc = 64 列的最大值 m_tile.
            // 每行的前 4 列结果相同, 都是该行在当前 tile 的 64 个分数中的最大值
            float partial_max = (smax[tid / kMmaTileSeqLenK][tid % kMmaTileSeqLenK]);
            float tile_max = warp_reduce_max<float, 4>(partial_max);
            smax[tid / kMmaTileSeqLenK][tid % kMmaTileSeqLenK] = (tile_max);
            __syncthreads();

#pragma unroll
            for (int i = 0; i < kWarpTileSeqLenQ; ++i) {
                // 计算当前 tile 对 l 的贡献;先使用 m_new = max(m_old, m_tile) 统一指数基准.
                // 每个分数变成 P = exp(score * scale - m_new),此处尚未除以 l.
                float local_sum[2] = {0.0f, 0.0f};
                float m0 = smax[warp_QP * 32 + i * 16 + 0 * 8 + (lane / 4)][0];

                float m1 = smax[warp_QP * 32 + i * 16 + 1 * 8 + (lane / 4)][0];

                float old_m0 = row_max[i][0];
                float old_m1 = row_max[i][1];

                m0 = max(old_m0, m0);
                m1 = max(old_m1, m1);

#pragma unroll
                for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                    float2 score0 = __half22float2(HALF2(rs[i][j][0]));
                    float2 score1 = __half22float2(HALF2(rs[i][j][1]));

                    score0.x = __expf(__fmaf_rn(score0.x, scale, -m0));
                    score0.y = __expf(__fmaf_rn(score0.y, scale, -m0));
                    score1.x = __expf(__fmaf_rn(score1.x, scale, -m1));
                    score1.y = __expf(__fmaf_rn(score1.y, scale, -m1));
                    local_sum[0] += (score0.x + score0.y);
                    local_sum[1] += (score1.x + score1.y);

                    HALF2(rs[i][j][0]) = __float22half2_rn(score0);
                    HALF2(rs[i][j][1]) = __float22half2_rn(score1);
                }

                // 连续 4 个 lane 合并同一行的指数和,得到该 warp 负责的 16 列之和.
                local_sum[0] = warp_reduce_sum<float, 4>(local_sum[0]);
                local_sum[1] = warp_reduce_sum<float, 4>(local_sum[1]);

                if (lane % 4 == 0) {
                    ssum[warp_QP * 32 + i * 16 + 0 * 8 + (lane / 4)][warp_KV] = local_sum[0];
                    ssum[warp_QP * 32 + i * 16 + 1 * 8 + (lane / 4)][warp_KV] = local_sum[1];
                }
            }
            __syncthreads();

            // 再合并 4 个 KV warp,得到当前 tile 全部 64 列的 l_tile.
            // ssum 此时只保存本轮的贡献;历史 l 的缩放与合并在 PV 计算后进行.
            float partial_sum = (ssum[tid / kMmaTileSeqLenK][tid % kMmaTileSeqLenK]);
            float tile_sum = warp_reduce_sum<float, 4>(partial_sum);
            ssum[tid / kMmaTileSeqLenK][tid % kMmaTileSeqLenK] = (tile_sum);
            __syncthreads();

#pragma unroll
            for (int i = 0; i < kWarpTileSeqLenQ; ++i) {
#pragma unroll
                for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                    // 将 4 个 lane 各自持有的 2 个 FP16 拼成一行连续 8 个 FP16.
                    // 写入 SMem 后,PV 阶段可以跨 warp 读取 P,并转换成 MMA 输入布局.
                    uint32_t pack[2][4];
                    pack[0][0] = rs[i][j][0];
                    pack[1][0] = rs[i][j][1];
                    pack[0][1] = __shfl_sync((0xffffffff), rs[i][j][0], lane + 1, 4);
                    pack[0][2] = __shfl_sync((0xffffffff), rs[i][j][0], lane + 2, 4);
                    pack[0][3] = __shfl_sync((0xffffffff), rs[i][j][0], lane + 3, 4);
                    pack[1][1] = __shfl_sync((0xffffffff), rs[i][j][1], lane + 1, 4);
                    pack[1][2] = __shfl_sync((0xffffffff), rs[i][j][1], lane + 2, 4);
                    pack[1][3] = __shfl_sync((0xffffffff), rs[i][j][1], lane + 3, 4);

                    if (lane % 4 == 0) {
                        // 每 lane 提供 4 个 half; 每 4 个 lane 选首 lane 写回两行各 8 个 half.
                        constexpr int elems = kMmaAtomM * kMmaAtomN / WARP_SIZE;
                        const int st_smem_p_r = warp_QP * (kMmaAtomM * kWarpTileSeqLenQ) + i * kMmaAtomM + lane / 4;
                        const int st_smem_p_c = warp_KV * (kMmaAtomN * kWarpTileSeqLenK) + j * (2 * elems);
                        half* st_smem_p = S_tile_smem + st_smem_p_r * (Bc + kPad) + st_smem_p_c;
                        LDST128BITS(st_smem_p[0]) = LDST128BITS(pack[0][0]);
                        LDST128BITS(st_smem_p[(kMmaAtomM / 2) * (Bc + kPad)]) = LDST128BITS(pack[1][0]);
                    }
                }
            }
        }  // rs 的生命周期结束;未归一化的 P 已写入 SMem.
        __syncthreads();

        // PV 计算前等待当前 V 搬运完成;stage = 2 且存在下一块 K 时,允许最新的 K 搬运继续执行.
        // 最后一轮或 stage = 1 时等待所有已提交搬运完成,再同步整个 block.
        if constexpr (kStage > 1) {
            if ((tile + 1) < Tc) {
                CP_ASYNC_WAIT_GROUP(1);
            } else {
                CP_ASYNC_WAIT_GROUP(0);
            }
        } else {
            CP_ASYNC_WAIT_GROUP(0);
        }
        __syncthreads();

        // 当前 K/V tile 的 PV 累加寄存器,保存本轮对输出分子的贡献.
        uint32_t pv[kWarpTileSeqLenP][kWarpTileHeadDimV][2];
        fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, 2>(pv, 0);
#pragma unroll
        for (int kv = 0; kv < (Bc / kMmaAtomK); ++kv) {
            uint32_t rp[kWarpTileSeqLenP][4];
            uint32_t rv[kWarpTileHeadDimV][2];

            // P @ V:8 个 warp 按 2 组 query 行,4 组输出列排列.
            // P 保存未归一化的指数值,全部 K/V tile 累加完后才除以 row_sum.
            // 每条 MMA 指令产生 16 * 8 个输出值,归约维度 K = 16.
            // 此处 warp_KV 选择 V 和输出的特征列分块.
            //
            //                 | warp_KV 0 | warp_KV 1 | warp_KV 2 | warp_KV 3 |
            //     ------------+-----------+-----------+-----------+-----------+
            //     warp_QP 0   |  warp 0   |  warp 2   |  warp 4   |  warp 6   |
            //     warp_QP 1   |  warp 1   |  warp 3   |  warp 5   |  warp 7   |
            //
            // D = 128 时,kWarpTileSeqLenP = 2,kWarpTileHeadDimV = D / 32 = 4.
            // 每个 warp 覆盖 (16 * 2) * (8 * 4) = 32 * 32 个输出值.
            // 当前 K/V tile 的计算为 P[64,64] @ V_tile[64,128],得到 pv[64,128].
            // 下图每个数字代表一个 16 * 8 的输出片段,数字为负责该片段的 warp 编号.
            //
            //                                  V 的特征列 / 输出列
            //                 |     0-31    |    32-63    |    64-95    |    96-127   |
            //     ------------+-------------+-------------+-------------+-------------+
            //     Q 行   0-15 |  0  0  0  0 |  2  2  2  2 |  4  4  4  4 |  6  6  6  6 | warp_QP 0
            //           16-31 |  0  0  0  0 |  2  2  2  2 |  4  4  4  4 |  6  6  6  6 | warp_QP 0
            //     ------------+-------------+-------------+-------------+-------------+
            //           32-47 |  1  1  1  1 |  3  3  3  3 |  5  5  5  5 |  7  7  7  7 | warp_QP 1
            //           48-63 |  1  1  1  1 |  3  3  3  3 |  5  5  5  5 |  7  7  7  7 | warp_QP 1
            //
            // 每轮 kv 计算 P_warp[32,16] @ V_warp[16,32],累加到该 warp 的 pv[32,32].
            // kv = 0~3 遍历全部 Bc = 64 个归约位置,对应 P 的列和 V 的行.
            // i = 0~1,j = 0~3,每轮 kv 执行 8 条 MMA,每个 warp 共执行 32 条.
            // D = 64 时,每个 warp 覆盖 32 * 16 个输出值,整个 block 覆盖 64 * 64.

#pragma unroll
            for (int i = 0; i < kWarpTileSeqLenP; ++i) {
                constexpr int elems = kMmaAtomM * kMmaAtomK / WARP_SIZE;
                const int ld_smem_p_r = warp_QP * (kMmaAtomM * kWarpTileSeqLenP) + i * kMmaAtomM + lane % kMmaAtomM;
                const int ld_smem_p_c = kv * kMmaAtomK + (lane / kMmaAtomM) * elems;
                uint32_t ld_smem_p = smem_S_base_ptr + (ld_smem_p_r * (Bc + kPad) + ld_smem_p_c) * sizeof(half);
                LDMATRIX_X4(rp[i][0], rp[i][1], rp[i][2], rp[i][3], ld_smem_p);
            }

#pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                // x2.trans: 每 lane 接收 4 个 half, 前 16 个 lane 提供每行 8 个 half 的地址.
                constexpr int elems = kMmaAtomK * kMmaAtomN / WARP_SIZE;
                const int ld_smem_v_r = kv * kMmaAtomK + lane % kMmaAtomK;
                const int ld_smem_v_c = warp_KV * (kMmaAtomN * kWarpTileHeadDimV) + j * (2 * elems);
                uint32_t ld_smem_v = smem_V_base_ptr + (ld_smem_v_r * (kHeadDim + kPad) + ld_smem_v_c) * sizeof(half);
                LDMATRIX_X2_T(rv[j][0], rv[j][1], ld_smem_v);
            }

#pragma unroll
            for (int i = 0; i < kWarpTileSeqLenP; ++i) {
#pragma unroll
                for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                    HMMA16816(pv[i][j][0], pv[i][j][1], rp[i][0], rp[i][1], rp[i][2], rp[i][3], rv[j][0], rv[j][1], pv[i][j][0], pv[i][j][1]);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < kWarpTileSeqLenP; ++i) {
            // 合并历史结果与当前 tile:out_new = alpha * out_old + pv,l_new = alpha * l_old + l_tile.
            float m0 = smax[warp_QP * 32 + i * 16 + 0 * 8 + (lane / 4)][0];
            float m1 = smax[warp_QP * 32 + i * 16 + 1 * 8 + (lane / 4)][0];
            float sum0 = ssum[warp_QP * 32 + i * 16 + 0 * 8 + (lane / 4)][0];
            float sum1 = ssum[warp_QP * 32 + i * 16 + 1 * 8 + (lane / 4)][0];

            float old_m0 = row_max[i][0];
            float old_m1 = row_max[i][1];

            m0 = max(old_m0, m0);
            m1 = max(old_m1, m1);

            // 第一轮没有历史贡献,将旧最大值设为当前值,使 alpha = 1;此时 out 和 l 都为零.
            // 后续轮次保留旧最大值,按 alpha = exp(m_old - m_new) 缩放历史贡献.
            old_m0 = (tile > 0 ? old_m0 : m0);
            old_m1 = (tile > 0 ? old_m1 : m1);

            float alpha0 = __expf(old_m0 - m0);
            float alpha1 = __expf(old_m1 - m1);

#pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                float2 pv0 = __half22float2(HALF2(pv[i][j][0]));
                float2 pv1 = __half22float2(HALF2(pv[i][j][1]));
                float2 out0 = __half22float2(HALF2(out[i][j][0]));
                float2 out1 = __half22float2(HALF2(out[i][j][1]));

                // 更新输出分子:历史 out 调整到新最大值基准后,加上当前 tile 的 P @ V.
                // 这里仍未归一化,同一行的全部输出列使用相同的 alpha.
                out0.x = __fmaf_rn(alpha0, out0.x, pv0.x);
                out0.y = __fmaf_rn(alpha0, out0.y, pv0.y);
                out1.x = __fmaf_rn(alpha1, out1.x, pv1.x);
                out1.y = __fmaf_rn(alpha1, out1.y, pv1.y);
                HALF2(out[i][j][0]) = __float22half2_rn(out0);
                HALF2(out[i][j][1]) = __float22half2_rn(out1);
            }

            float old_sum0 = row_sum[i][0];
            float old_sum1 = row_sum[i][1];

            // 更新累计指数和:l_new = alpha * l_old + l_tile.
            row_sum[i][0] = (__fmaf_rn(alpha0, old_sum0, sum0));
            row_sum[i][1] = (__fmaf_rn(alpha1, old_sum1, sum1));

            // 保存新的累计最大值,供下一轮 K/V tile 使用.
            row_max[i][0] = m0;
            row_max[i][1] = m1;
        }

        if constexpr (kStage > 1) {
            if ((tile + 1) < Tc) {
                CP_ASYNC_WAIT_GROUP(0);
            }
            __syncthreads();
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < kWarpTileSeqLenP; ++i) {
        // 最终归一化:全部 K/V tile 已累加完毕,对每行计算 O = out / l.
        // 每行只求一次 1 / l,再用于该行负责的所有输出列;0,1 两行相差 8.
        float inv_sum0 = __frcp_rn(row_sum[i][0]);
        float inv_sum1 = __frcp_rn(row_sum[i][1]);
#pragma unroll
        for (int j = 0; j < kWarpTileHeadDimV; ++j) {
            float2 out0 = __half22float2(HALF2(out[i][j][0]));
            float2 out1 = __half22float2(HALF2(out[i][j][1]));
            out0.x = inv_sum0 * out0.x;
            out0.y = inv_sum0 * out0.y;
            out1.x = inv_sum1 * out1.x;
            out1.y = inv_sum1 * out1.y;
            HALF2(out[i][j][0]) = __float22half2_rn(out0);
            HALF2(out[i][j][1]) = __float22half2_rn(out1);
        }
    }

#pragma unroll
    for (int i = 0; i < kWarpTileSeqLenP; ++i) {
#pragma unroll
        for (int j = 0; j < kWarpTileHeadDimV; ++j) {
            // 汇集连续 4 个 lane 的寄存器,每行拼成 8 个 FP16,由组内第一个 lane 一次写回 16 字节.
            uint32_t pack[2][4];
            pack[0][0] = out[i][j][0];
            pack[1][0] = out[i][j][1];
            pack[0][1] = __shfl_sync((0xffffffff), out[i][j][0], lane + 1, 4);
            pack[0][2] = __shfl_sync((0xffffffff), out[i][j][0], lane + 2, 4);
            pack[0][3] = __shfl_sync((0xffffffff), out[i][j][0], lane + 3, 4);
            pack[1][1] = __shfl_sync((0xffffffff), out[i][j][1], lane + 1, 4);
            pack[1][2] = __shfl_sync((0xffffffff), out[i][j][1], lane + 2, 4);
            pack[1][3] = __shfl_sync((0xffffffff), out[i][j][1], lane + 3, 4);

            if (lane % 4 == 0) {
                // 写回输出矩阵 O:q_tile_id 确定 block 的 Q 行起点,warp_QP 选择 32 行分块.
                // i 选择其中的 16 行,lane / 4 选择片段内的行;第二次写回的行号再加 8.
                // warp_KV 选择输出列分块,j 选择其中连续的 8 列.
                // 每 lane 提供 4 个 half; 每 4 个 lane 选首 lane 写回两行各 8 个 half.
                constexpr int elems = kMmaAtomM * kMmaAtomN / WARP_SIZE;
                const int st_gmem_o_r = q_tile_id * Br + warp_QP * (kMmaAtomM * kWarpTileSeqLenP) + i * kMmaAtomM + lane / 4;
                const int st_gmem_o_c = warp_KV * (kMmaAtomN * kWarpTileHeadDimV) + j * (2 * elems);
                half* st_gmem_o = o_start + st_gmem_o_r * kHeadDim + st_gmem_o_c;
                LDST128BITS(st_gmem_o[0]) = LDST128BITS(pack[0][0]);
                LDST128BITS(st_gmem_o[(kMmaAtomM / 2) * kHeadDim]) = LDST128BITS(pack[1][0]);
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
extern "C" void fa1_fill_inputs(void* q_, void* k_, void* v_, size_t count, uint32_t seed) {
    random_state = seed;
    half* ptrs[3] = {(half*)q_, (half*)k_, (half*)v_};
    for (int t = 0; t < 3; ++t)
        for (size_t i = 0; i < count; ++i) {
            // 生成 [-1, 1] 范围内,步长为 0.001 的随机数,再转换为 FP16.
            float x = (int(random_u32() % 2001) - 1000) / 1000.f;
            ptrs[t][i] = __float2half_rn(x);
        }
}
extern "C" uint64_t fa1_input_hash(const void* q, const void* k, const void* v, size_t count) {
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
#ifndef FA1_LIBRARY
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
                      int H,  // Q 与 K/V 的 head 数相同
                      int N,  // Q 与 K/V 的序列长度相同
                      int samples,
                      uint64_t hash) {
    size_t count = size_t(B) * H * N * D, bytes = count * sizeof(half);
    constexpr int stage = S;
    // 若 stage = 2, pad = 8, D = 128, 分配 77 KiB
    constexpr int dynamic_smem = (64 * (D + 8) + (S + 1) * 64 * (D + 8) + 64 * (64 + 8)) * sizeof(half);
    // 允许这个 kernel 的每个线程块使用最多 96 KiB 的动态共享内存.
    check(cudaFuncSetAttribute(flash_attn_mma_stages_split_kv_kernel<D, 16, 8, 16, 2, 4, 2, 4, 2, 2, 2, D / 32, S, 8>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               98304));  // 96 * 1024
    check(cudaMemset(o, 0xff, bytes));
    flash_attn_mma_stages_split_kv_kernel<D, 16, 8, 16, 2, 4, 2, 4, 2, 2, 2, D / 32, S, 8>
        <<<dim3(N / 64, B * H), 256, dynamic_smem>>>(q, k, v, o, N, H);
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
        flash_attn_mma_stages_split_kv_kernel<D, 16, 8, 16, 2, 4, 2, 4, 2, 2, 2, D / 32, S, 8>
            <<<dim3(N / 64, B * H), 256, dynamic_smem>>>(q, k, v, o, N, H);
    }
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int round = 0; round < 5; ++round) {
        check(cudaEventRecord(start));
        for (int i = 0; i < 20; ++i) {
            flash_attn_mma_stages_split_kv_kernel<D, 16, 8, 16, 2, 4, 2, 4, 2, 2, 2, D / 32, S, 8>
                <<<dim3(N / 64, B * H), 256, dynamic_smem>>>(q, k, v, o, N, H);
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
    check(cudaFuncGetAttributes(&attributes, flash_attn_mma_stages_split_kv_kernel<D, 16, 8, 16, 2, 4, 2, 4, 2, 2, 2, D / 32, S, 8>));
    int blocks;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
                                                        flash_attn_mma_stages_split_kv_kernel<D, 16, 8, 16, 2, 4, 2, 4, 2, 2, 2, D / 32, S, 8>,
                                                        256,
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
    // 每个 batch/head:N == 256 时检查全部行,否则均匀选取 8 行(含首尾).
    int samples = N == 256 ? N : 8;
    float* ref = (float*)malloc(size_t(B) * H * samples * D * sizeof(float));
    if (!q || !k || !v || !out || !ref) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }
    fa1_fill_inputs(q, k, v, count, seed);
    uint64_t hash = fa1_input_hash(q, k, v, count);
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
