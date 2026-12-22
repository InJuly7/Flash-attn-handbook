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

#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(static_cast<uint32_t>(dst)), "l"(src), "n"(bytes))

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

static constexpr int kWarpSize = 32;

template <typename T = float, const int kWarpWidth = kWarpSize>
__device__ __forceinline__ T warp_reduce_sum(T val) {
#pragma unroll
    for (int mask = kWarpWidth >> 1; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, kWarpWidth);
    }
    return val;
}

template <typename T = float, const int kWarpWidth = kWarpSize>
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

template <typename T, int M>
__device__ inline void fill_1D_regs(T (&R)[M], T val) {
#pragma unroll
    for (int i = 0; i < M; ++i) R[i] = val;
}

// 每个线程块处理 Q_tile[Br,d],并遍历完整的 K/V[N,d].
// 沿 Q 行方向在线程束之间划分计算,所有线程束共享同一块 K/V,
//
// 当前 run_stage 的配置: padQ/K/V=8.
// D=64: q_warps=4,Br=64,k_values=8,Bc=64,线程数=128.
// D=128: q_warps=8,Br=128,k_values=16,Bc=128,线程数=256.
// D=64 时,S/P 分块为 [64,64],4 个线程束各处理 16 行,共享同一块 K/V:
// |   64x64  |      warp_KV 0       |
// | warp_QP 0 | MMA 0 ... MMA 0 (x8) |
// | warp_QP 1 | MMA 1 ... MMA 1 (x8) |
// | warp_QP 2 | MMA 2 ... MMA 2 (x8) |
// | warp_QP 3 | MMA 3 ... MMA 3 (x8) |
// D=128 时,S/P 分块为 [128,128],8 个线程束各处理 16 行,共享同一块 K/V:
// |  128x128 |      warp_KV 0        |
// | warp_QP 0 | MMA 0 ... MMA 0 (x16) |
// | warp_QP 1 | MMA 1 ... MMA 1 (x16) |
// | warp_QP 2 | MMA 2 ... MMA 2 (x16) |
// | warp_QP 3 | MMA 3 ... MMA 3 (x16) |
// | warp_QP 4 | MMA 4 ... MMA 4 (x16) |
// | warp_QP 5 | MMA 5 ... MMA 5 (x16) |
// | warp_QP 6 | MMA 6 ... MMA 6 (x16) |
// | warp_QP 7 | MMA 7 ... MMA 7 (x16) |
//
// Q@K^T=[Br(M),d(K)]@[d(K),Bc(N)]
// P@V=[Br(M),Bc(K)]@[Bc(K),d(N)]
// Q/K 沿头维度 d 分片,共享内存只保存 Q[Br,16] 和 K[Bc,16].
// QK 计算结束后,V[16,d] 复用 Q/K 的共享内存,沿 Bc 方向分片计算 P@V.
template <const int kHeadDim,             // 每个注意力头的维度 D,支持 64/128
          const int kMmaAtomM,            // MMA 指令的 M 维度,取 16
          const int kMmaAtomN,            // MMA 指令的 N 维度,取 8
          const int kMmaAtomK,            // MMA 指令的归约维度 K,取 16
          const int kMmaTileSeqLenQ,      // QK 计算沿 Q 行方向分配的线程束组数, 取 4/8, 基础行数为 16
          const int kMmaTileSeqLenK,      // QK 计算沿 K 行方向分配的线程束组数, 取 1, 基础列数为 8
          const int kMmaTileSeqLenP,      // PV 计算沿输出行方向分配的线程束组数, 必须等于 kMmaTileSeqLenQ
          const int kMmaTileHeadDimV,     // PV 计算沿输出列方向分配的线程束组数, 取 1
          const int kWarpTileSeqLenQ,     // 每个线程束组沿 Q 行方向计算的片段数, 取 1, 每束处理 16 行
          const int kWarpTileSeqLenK,     // 每个线程束组在 QK 中沿 K 序列方向计算的 MMA 片段数 取 8/16, 每片段 8 列, 覆盖 64/128 列
          const int kWarpTileSeqLenP,     // 每个线程束组在 PV 中沿 M(P 行)方向计算的 MMA 片段数, 每片段 16 行, 取 1 覆盖 16 行
          const int kWarpTileHeadDimV,    // 每个线程束组沿 PV 输出列方向计算的片段数,取 D/8
          const int kOStorageAccFloat32,  // 累计输出的存储精度: 0 为 FP16,1 为 FP32;当前调用取 1
          const int kStage,               // 流水线阶段数,取 1 或 2
          const int kPadQ,                // Q 的每行填充元素数,当前调用取 8
          const int kPadK,                // K 的每行填充元素数,当前调用取 8
          const int kPadV>                // V 的每行填充元素数,当前调用取 8
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK)
    flash_attn_mma_stages_split_q_tiling_qk_kernel(half* Q, half* K, half* V, half* O, int QKV_seqlen, int QKV_head) {
    static_assert(kMmaAtomM == 16 && kMmaAtomN == 8 && kMmaAtomK == 16);  // m16n8k16
    static_assert(kMmaTileSeqLenQ <= 8 && kMmaTileSeqLenK == 1);
    static_assert(kMmaTileSeqLenP <= 8 && kMmaTileHeadDimV == 1);
    static_assert(kWarpTileSeqLenQ == 1 && kWarpTileSeqLenK <= 16);
    static_assert(kWarpTileSeqLenP == 1 && kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV)));
    static_assert(kOStorageAccFloat32 == 0 || kOStorageAccFloat32 == 1);
    static_assert(kStage < 3 && kStage > 0);
    static_assert(kPadQ >= 0 && kPadQ % 8 == 0);                        // 0,8
    static_assert(kPadK >= 0 && kPadK % 8 == 0);                        // 0,8
    static_assert(kPadV >= 0 && kPadV % 8 == 0);                        // 0,8
    constexpr int Br = kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ;  // D=64/128: Br=64/128.
    constexpr int Bc = kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK;  // D=64/128: kWarpTileSeqLenK=8/16,Bc=64/128.
    static_assert(Br >= Bc);
    constexpr int kNumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;  // D=64/128: 32*4/8=128/256

    // grid(div_ceil(QKV_seqlen, Br), QKV_batch * QKV_head), (x,y)
    const int Q_tile_id = blockIdx.x;     // Q 行分块编号,范围 [0,Tr)
    const int tid = threadIdx.x;          // 线程块内的线程编号
    const int lane_id = tid % WARP_SIZE;  // 0~31
    const int warp_QP = tid / WARP_SIZE;  // 当前为 0~3/7,各处理 16 行
    const int warp_KV = 0;
    const int head_offset = blockIdx.y * QKV_seqlen * kHeadDim;  // 当前批次和注意力头在 Q/K/V/O 中的起始偏移

    // Q/K 使用不同的共享内存区域,各保存 kStage 个沿 d 方向的分片(kMmaAtomK).
    // QK 计算结束后,V 复用 Q/K 的共享内存,保存 kStage 个沿 Bc 方向的分片.
    // 共享内存占用按 max(kStage*(Q 分片大小+K 分片大小),kStage*V 分片大小) 计算,并计入行填充.
    extern __shared__ half smem[];
    constexpr int Q_tile_size = Br * (kMmaAtomK + kPadQ);        // D=64/128,padQ=8: 64/128*24 个 half,3/6 KiB
    constexpr int K_tile_size = Bc * (kMmaAtomK + kPadK);        // D=64/128,padK=8: 64/128*24 个 half,3/6 KiB
    constexpr int V_tile_size = kMmaAtomK * (kHeadDim + kPadV);  // D=64/128,padV=8: 16*72/136 个 half,2.25/4.25 KiB

    half* Q_tile_smem = smem;
    half* K_tile_smem = Q_tile_smem + kStage * Q_tile_size;  // K 的缓冲槽位于全部 Q 缓冲槽之后
    half* V_tile_smem = Q_tile_smem;                         // QK 计算结束后,V 从共享内存起始地址复用 Q/K 空间

    const uint32_t smem_Q_base_ptr = __cvta_generic_to_shared(Q_tile_smem);
    const uint32_t smem_K_base_ptr = __cvta_generic_to_shared(K_tile_smem);
    const uint32_t smem_V_base_ptr = __cvta_generic_to_shared(V_tile_smem);

    // 线程块的online-softmax 状态: 每个 lane 保存所负责行的累计最大值 m_old 和指数和 l_old,使用 FP32 精度.
    float lane_block_row_max_old[kWarpTileSeqLenQ][2];
    float lane_block_row_sum_old[kWarpTileSeqLenQ][2];
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_block_row_max_old, -INFINITY);
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_block_row_sum_old, 0.0f);

    // 累计输出 R_D,每轮将重缩放后的旧输出与 R_O(当前块的计算结果) 相加.
    // R_D 选择 FP32 或 FP16 存储. kWarpTileHeadDimV == Dv/8 == 8/16
    uint32_t R_D[kWarpTileSeqLenP][kWarpTileHeadDimV][(kOStorageAccFloat32) ? 4 : 2];
    fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, ((kOStorageAccFloat32) ? 4 : 2)>(R_D, 0);

    // 沿 K 的序列长度分块迭代,每次处理 K_tile[Bc,d].
    // 当前分块计算 S_tile[Br,Bc]=Q_tile[Br,d]@K_tile[Bc,d].
    const int Tc = div_ceil(QKV_seqlen, Bc);
#pragma unroll 1
    for (int tile_K_seqlen = 0; tile_K_seqlen < Tc; ++tile_K_seqlen) {
        // 每一轮处理新的 K/V 分块时，必须重新加载 Q 的首个分片
        // kStage=2 时,先加载首个 Q/K 分片,再边计算边预取下一个分片.
        if constexpr (kStage > 1) {
#pragma unroll
            for (int stage = 0; stage < (kStage - 1); ++stage) {
                {
                    // 每次 cp.async 复制 8 个 half == 16B
                    // D=128/64 时每线程搬运 8 个 half.
                    constexpr int elems = Br * kMmaAtomK / kNumThreads;
                    const int ld_gmem_q_r = Q_tile_id * Br + tid * elems / kMmaAtomK;
                    if (ld_gmem_q_r >= QKV_seqlen) return;
                    const int ld_gmem_q_c = stage * kMmaAtomK + tid * elems % kMmaAtomK;
                    const int st_smem_q_r = tid * elems / kMmaAtomK;
                    const int st_smem_q_c = tid * elems % kMmaAtomK;
                    const half* ld_gmem_q = Q + head_offset + ld_gmem_q_r * kHeadDim + ld_gmem_q_c;
                    const uint32_t st_smem_q =
                        smem_Q_base_ptr + (stage * Q_tile_size + st_smem_q_r * (kMmaAtomK + kPadQ) + st_smem_q_c) * sizeof(half);
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        CP_ASYNC_CG(st_smem_q + i * sizeof(half), ld_gmem_q + i, 16);
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }

                {
                    // 每次 cp.async 复制 8 个 half == 16B
                    // D=128/64 时每线程搬运 8 个 half.
                    constexpr int elems = Bc * kMmaAtomK / kNumThreads;
                    const int ld_gmem_k_r = tile_K_seqlen * Bc + tid * elems / kMmaAtomK;
                    const int ld_gmem_k_c = stage * kMmaAtomK + tid * elems % kMmaAtomK;
                    const int st_smem_k_r = tid * elems / kMmaAtomK;
                    const int st_smem_k_c = tid * elems % kMmaAtomK;
                    const half* ld_gmem_k = K + head_offset + ld_gmem_k_r * kHeadDim + ld_gmem_k_c;
                    const uint32_t st_smem_k =
                        smem_K_base_ptr + (stage * K_tile_size + st_smem_k_r * (kMmaAtomK + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }
            }

            // 等待预取的 Q/K 分片写入共享内存.
            CP_ASYNC_WAIT_GROUP(kStage - 2);
            __syncthreads();
        }

        // 沿头维度 d 迭代,每次处理归约维度为 kMmaAtomK=16 的片段.
        uint32_t R_S[kWarpTileSeqLenQ][kWarpTileSeqLenK][2];
        fill_3D_regs<uint32_t, kWarpTileSeqLenQ, kWarpTileSeqLenK, 2>(R_S, 0);
#pragma unroll
        for (int tile_K_d = 0; tile_K_d < (kHeadDim / kMmaAtomK); ++tile_K_d) {
            const int smem_sel = (tile_K_d) % kStage;  // 当前 Q/K 分片所在的共享内存槽

            // 预取下一个沿 d 方向的 Q/K 分片,与当前分片的 QK 计算重叠.
            if constexpr (kStage > 1) {
                if ((tile_K_d + 1) < (kHeadDim / kMmaAtomK)) {
                    const int smem_sel_next = (tile_K_d + (kStage - 1)) % kStage;  // 下一个 Q/K 分片写入的共享内存槽

                    {
                        // 每次 cp.async 复制 8 个 half == 16B
                        // D=128/64 时每线程搬运 8 个 half.
                        constexpr int elems = Br * kMmaAtomK / kNumThreads;
                        const int ld_gmem_q_r = Q_tile_id * Br + tid * elems / kMmaAtomK;
                        if (ld_gmem_q_r >= QKV_seqlen) return;
                        const int ld_gmem_q_c = (tile_K_d + 1) * kMmaAtomK + tid * elems % kMmaAtomK;
                        const int st_smem_q_r = tid * elems / kMmaAtomK;
                        const int st_smem_q_c = tid * elems % kMmaAtomK;
                        const half* ld_gmem_q = Q + head_offset + ld_gmem_q_r * kHeadDim + ld_gmem_q_c;
                        const uint32_t st_smem_q =
                            smem_Q_base_ptr + (smem_sel_next * Q_tile_size + st_smem_q_r * (kMmaAtomK + kPadQ) + st_smem_q_c) * sizeof(half);
#pragma unroll
                        for (int i = 0; i < elems; i += 8) {
                            CP_ASYNC_CG(st_smem_q + i * sizeof(half), ld_gmem_q + i, 16);
                        }
                        CP_ASYNC_COMMIT_GROUP();
                    }

                    {
                        // 每次 cp.async 复制 8 个 half == 16B
                        // D=128/64 时每线程搬运 8 个 half.
                        constexpr int elems = Bc * kMmaAtomK / kNumThreads;
                        const int ld_gmem_k_r = tile_K_seqlen * Bc + tid * elems / kMmaAtomK;
                        const int ld_gmem_k_c = (tile_K_d + 1) * kMmaAtomK + tid * elems % kMmaAtomK;
                        const int st_smem_k_r = tid * elems / kMmaAtomK;
                        const int st_smem_k_c = tid * elems % kMmaAtomK;
                        const half* ld_gmem_k = K + head_offset + ld_gmem_k_r * kHeadDim + ld_gmem_k_c;
                        const uint32_t st_smem_k =
                            smem_K_base_ptr + (smem_sel_next * K_tile_size + st_smem_k_r * (kMmaAtomK + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                        for (int i = 0; i < elems; i += 8) {
                            CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                        }
                        CP_ASYNC_COMMIT_GROUP();
                    }
                }
            } else {
                {
                    // 每次 cp.async 复制 8 个 half == 16B
                    // D=128/64 时每线程搬运 8 个 half.
                    constexpr int elems = Br * kMmaAtomK / kNumThreads;
                    const int ld_gmem_q_r = Q_tile_id * Br + tid * elems / kMmaAtomK;
                    if (ld_gmem_q_r >= QKV_seqlen) return;
                    const int ld_gmem_q_c = tile_K_d * kMmaAtomK + tid * elems % kMmaAtomK;
                    const int st_smem_q_r = tid * elems / kMmaAtomK;
                    const int st_smem_q_c = tid * elems % kMmaAtomK;
                    const half* ld_gmem_q = Q + head_offset + ld_gmem_q_r * kHeadDim + ld_gmem_q_c;
                    const uint32_t st_smem_q =
                        smem_Q_base_ptr + (smem_sel * Q_tile_size + st_smem_q_r * (kMmaAtomK + kPadQ) + st_smem_q_c) * sizeof(half);
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        CP_ASYNC_CG(st_smem_q + i * sizeof(half), ld_gmem_q + i, 16);
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }

                {
                    // 每次 cp.async 复制 8 个 half == 16B
                    // D=128/64 时每线程搬运 8 个 half.
                    constexpr int elems = Bc * kMmaAtomK / kNumThreads;
                    const int ld_gmem_k_r = tile_K_seqlen * Bc + tid * elems / kMmaAtomK;
                    const int ld_gmem_k_c = tile_K_d * kMmaAtomK + tid * elems % kMmaAtomK;
                    const int st_smem_k_r = tid * elems / kMmaAtomK;
                    const int st_smem_k_c = tid * elems % kMmaAtomK;
                    const half* ld_gmem_k = K + head_offset + ld_gmem_k_r * kHeadDim + ld_gmem_k_c;
                    const uint32_t st_smem_k =
                        smem_K_base_ptr + (smem_sel * K_tile_size + st_smem_k_r * (kMmaAtomK + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                    for (int i = 0; i < elems; i += 8) {
                        CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }

                // 等待当前 Q/K 分片加载完成.
                CP_ASYNC_WAIT_GROUP(0);
                __syncthreads();
            }

            // R_Q 保存当前 Q[16,16] 片段,每线程持有 8 个 half.
            uint32_t R_Q[kWarpTileSeqLenQ][4];
            static_assert(kWarpTileSeqLenQ == 1);
            {
                // 每个16*16片段, 每线程持有 8 个 half; 32个 lane 各提供一段连续的 8 个 half 的地址.
                constexpr int elems = kMmaAtomM * kMmaAtomK / WARP_SIZE;
                const int ld_smem_q_r = warp_QP * (kMmaAtomM * kWarpTileSeqLenQ) + lane_id % kMmaAtomM;
                const int ld_smem_q_c = (lane_id / kMmaAtomM) * elems;
                const uint32_t ld_smem_q =
                    smem_Q_base_ptr + (smem_sel * Q_tile_size + ld_smem_q_r * (kMmaAtomK + kPadQ) + ld_smem_q_c) * sizeof(half);
                LDMATRIX_X4(R_Q[0][0], R_Q[0][1], R_Q[0][2], R_Q[0][3], ld_smem_q);
            }

            // D=64/128 分别加载 kWarpTileSeqLenK = 8/16 个片段.
            uint32_t R_K[kWarpTileSeqLenK][2];
#pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                // 每个16*8片段, 每线程持有 4 个 half;
                // 前 16 个 lane 各提供一段 8 个 half 的地址.
                constexpr int elems = kMmaAtomN * kMmaAtomK / WARP_SIZE;
                const int ld_smem_k_r = warp_KV * (kMmaAtomN * kWarpTileSeqLenK) + j * kMmaAtomN + lane_id % kMmaAtomN;
                const int ld_smem_k_c = ((lane_id / kMmaAtomN) % 2) * (2 * elems);
                const uint32_t ld_smem_k =
                    smem_K_base_ptr + (smem_sel * K_tile_size + ld_smem_k_r * (kMmaAtomK + kPadK) + ld_smem_k_c) * sizeof(half);
                LDMATRIX_X2(R_K[j][0], R_K[j][1], ld_smem_k);
            }
            // 所有线程完成 Q/K 的共享内存读取后,下一个分片才可覆盖当前缓冲槽.
            if constexpr (kStage < 2) {
                __syncthreads();
            }

            static_assert(kWarpTileSeqLenQ == 1);
            {
#pragma unroll
                for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                    // 执行 S =QK^T MMA 计算
                    HMMA16816(R_S[0][j][0],
                              R_S[0][j][1],
                              R_Q[0][0],
                              R_Q[0][1],
                              R_Q[0][2],
                              R_Q[0][3],
                              R_K[j][0],
                              R_K[j][1],
                              R_S[0][j][0],
                              R_S[0][j][1]);
                }
            }

            if constexpr (kStage > 1) {
                // 等待预取的 Q/K 分片写入共享内存.
                CP_ASYNC_WAIT_GROUP(kStage - 2);
                __syncthreads();
            }
        }
        __syncthreads();

        // QK 计算结束,所有线程完成 Q/K 的共享内存读取后,开始加载首个 V[16,d] 分片.
        // 这时会覆盖SMemQ, SMemK, 所以每轮计算新的的 K_tile 要重新写入SMemQ
        if constexpr (kStage > 1) {
#pragma unroll
            for (int stage = 0; stage < (kStage - 1); ++stage) {
                {
                    // 每次 cp.async 复制 8 个 half == 16B
                    // D=128/64 时每线程搬运 8 个 half.
                    constexpr int elems = kMmaAtomK * kHeadDim / kNumThreads;
                    const int ld_gmem_v_r = tile_K_seqlen * Bc + stage * kMmaAtomK + tid * elems / kHeadDim;
                    const int ld_gmem_v_c = tid * elems % kHeadDim;
                    const int st_smem_v_r = tid * elems / kHeadDim;
                    const int st_smem_v_c = tid * elems % kHeadDim;
                    const half* ld_gmem_v = V + head_offset + ld_gmem_v_r * kHeadDim + ld_gmem_v_c;
                    const uint32_t st_smem_v =
                        smem_V_base_ptr + (stage * V_tile_size + st_smem_v_r * (kHeadDim + kPadV) + st_smem_v_c) * sizeof(half);
                    if constexpr (elems % 8 == 0) {
#pragma unroll
                        for (int i = 0; i < elems; i += 8) {
                            CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
                        }
                    } else {
                        static_assert(elems % 4 == 0);
#pragma unroll
                        for (int i = 0; i < elems; i += 4) {
                            // 每线程元素数为 4 的倍数且非 8 的倍数时,使用 64 位(8B)复制.
                            CP_ASYNC_CA(st_smem_v + i * sizeof(half), ld_gmem_v + i, 8);
                        }
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }
            }
        }

        // 当前 S/P 分块为 [Br,Bc],每个线程束独立处理 16 行.
        // online-softmax: 按行归约最大值和指数和.
        const float scale = 1.0f / sqrt((float)kHeadDim);
        // 对 [Br,Bc] 分块按行求最大值: 先在线程内归约,再在线程束内归约.
        float lane_row_max_new[kWarpTileSeqLenQ][2];
        fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_row_max_new, -INFINITY);
        {
#pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                // 不同线程持有的 S 片段布局 (m16n8k16,S 片段为 16x8):
                // 每个线程持有 s0,s1 两个 uint32_t 寄存器,每个寄存器打包两个 FP16 元素.
                // .l 表示低 16 位,.h 表示高 16 位;
                // s0=R_S[0][j][0],s1=R_S[0][j][1];图中列号为当前片段内的列号.
                // 行\列                0  1                  2  3                  4  5                  6  7
                // 0            T0: {s0.l, s0.h}      T1: {s0.l, s0.h}      T2: {s0.l, s0.h}      T3: {s0.l, s0.h}
                // 1            T4: {s0.l, s0.h}      T5: {s0.l, s0.h}      T6: {s0.l, s0.h}      T7: {s0.l, s0.h}
                // 2         ...
                // ...
                // 7           T28: {s0.l, s0.h}     T29: {s0.l, s0.h}     T30: {s0.l, s0.h}     T31: {s0.l, s0.h}
                // 8            T0: {s1.l, s1.h}      T1: {s1.l, s1.h}      T2: {s1.l, s1.h}      T3: {s1.l, s1.h}
                // 9            T4: {s1.l, s1.h}      T5: {s1.l, s1.h}      T6: {s1.l, s1.h}      T7: {s1.l, s1.h}
                // 10        ...
                // ...
                // 15          T28: {s1.l, s1.h}     T29: {s1.l, s1.h}     T30: {s1.l, s1.h}     T31: {s1.l, s1.h}
                half* t_hptr_S_0_1 = reinterpret_cast<half*>(&(R_S[0][j][0]));

                float tmp_max_0 = __half2float(__hmax(t_hptr_S_0_1[0], t_hptr_S_0_1[1])) * scale;
                float tmp_max_1 = __half2float(__hmax(t_hptr_S_0_1[2], t_hptr_S_0_1[3])) * scale;
                lane_row_max_new[0][0] = max(lane_row_max_new[0][0], tmp_max_0);
                lane_row_max_new[0][1] = max(lane_row_max_new[0][1], tmp_max_1);
            }

            // 在每组 4 个 lane 内归约行最大值.
            // 每个线程分别持有两行的局部最大值;
            // T0,T4,...,T28 对应各行首个元素的 lane.
            lane_row_max_new[0][0] = warp_reduce_max<float, 4>(lane_row_max_new[0][0]);
            lane_row_max_new[0][1] = warp_reduce_max<float, 4>(lane_row_max_new[0][1]);
        }

        // 对 [Br,Bc] 分块计算指数和: 先在线程内累加,再在每组 4 个 lane 内归约.
        float lane_row_sum_new[kWarpTileSeqLenQ][2];
        fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_row_sum_new, 0.0f);
        {
            float block_row_max_new_0 = lane_row_max_new[0][0];

            float block_row_max_new_1 = lane_row_max_new[0][1];

            float block_row_max_old_0 = lane_block_row_max_old[0][0];
            float block_row_max_old_1 = lane_block_row_max_old[0][1];

            // m_new=max(m_old,m_cur).
            block_row_max_new_0 = max(block_row_max_old_0, block_row_max_new_0);
            block_row_max_new_1 = max(block_row_max_old_1, block_row_max_new_1);

#pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                half* t_hptr_S_0_1 = reinterpret_cast<half*>(&(R_S[0][j][0]));

                // 计算 P=exp(S*scale-m_new),其中 fmaf(x,y,z)=x*y+z.
                float4 t_reg_S_0_1;
                t_reg_S_0_1.x = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[0]), scale, -block_row_max_new_0));
                t_reg_S_0_1.y = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[1]), scale, -block_row_max_new_0));
                t_reg_S_0_1.z = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[2]), scale, -block_row_max_new_1));
                t_reg_S_0_1.w = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[3]), scale, -block_row_max_new_1));
                lane_row_sum_new[0][0] += (t_reg_S_0_1.x + t_reg_S_0_1.y);
                lane_row_sum_new[0][1] += (t_reg_S_0_1.z + t_reg_S_0_1.w);

                // 逐元素将 P[Br,Bc]=exp(S*scale-m) 写回 R_S,替换原来的 S.
                t_hptr_S_0_1[0] = __float2half_rn(t_reg_S_0_1.x);
                t_hptr_S_0_1[1] = __float2half_rn(t_reg_S_0_1.y);
                t_hptr_S_0_1[2] = __float2half_rn(t_reg_S_0_1.z);
                t_hptr_S_0_1[3] = __float2half_rn(t_reg_S_0_1.w);
            }

            // 在每组 4 个 lane 内归约行指数和.
            lane_row_sum_new[0][0] = warp_reduce_sum<float, 4>(lane_row_sum_new[0][0]);
            lane_row_sum_new[0][1] = warp_reduce_sum<float, 4>(lane_row_sum_new[0][1]);
        }

        if constexpr (kStage > 1) {
            // 等待预取的 V 分片写入共享内存.
            CP_ASYNC_WAIT_GROUP(kStage - 2);
            __syncthreads();
        }

        // 下述 w=tile_V_Bc*2,表示当前 P 片段的起始索引.
        // 不同线程持有的 P 片段布局 (m16n8k16,P 片段为 16x16):
        // 每个线程持有 p0~p3 四个 uint32_t 寄存器,每个寄存器打包两个 FP16 元素.
        // .l 表示低 16 位,.h 表示高 16 位.
        // p0=R_S[0][w][0],p1=R_S[0][w][1],p2=R_S[0][w+1][0],p3=R_S[0][w+1][1].
        //
        // 第 0~7 列:
        // 行\列                0  1                  2  3                  4  5                  6  7
        // 0            T0: {p0.l, p0.h}      T1: {p0.l, p0.h}      T2: {p0.l, p0.h}      T3: {p0.l, p0.h}
        // 1            T4: {p0.l, p0.h}      T5: {p0.l, p0.h}      T6: {p0.l, p0.h}      T7: {p0.l, p0.h}
        // 2         ...
        // ...
        // 7           T28: {p0.l, p0.h}     T29: {p0.l, p0.h}     T30: {p0.l, p0.h}     T31: {p0.l, p0.h}
        // 8            T0: {p1.l, p1.h}      T1: {p1.l, p1.h}      T2: {p1.l, p1.h}      T3: {p1.l, p1.h}
        // 9            T4: {p1.l, p1.h}      T5: {p1.l, p1.h}      T6: {p1.l, p1.h}      T7: {p1.l, p1.h}
        // 10        ...
        // ...
        // 15          T28: {p1.l, p1.h}     T29: {p1.l, p1.h}     T30: {p1.l, p1.h}     T31: {p1.l, p1.h}
        //
        // 第 8~15 列:
        // 行\列                8  9                 10  11                12  13                14  15
        // 0            T0: {p2.l, p2.h}      T1:{p2.l, p2.h}       T2: {p2.l, p2.h}      T3: {p2.l, p2.h}
        // 1            T4: {p2.l, p2.h}      T5: {p2.l, p2.h}      T6: {p2.l, p2.h}      T7: {p2.l, p2.h}
        // 2         ...
        // ...
        // 7           T28: {p2.l, p2.h}     T29: {p2.l, p2.h}     T30: {p2.l, p2.h}     T31: {p2.l, p2.h}
        // 8            T0: {p3.l, p3.h}      T1: {p3.l, p3.h}      T2: {p3.l, p3.h}      T3: {p3.l, p3.h}
        // 9            T4: {p3.l, p3.h}      T5: {p3.l, p3.h}      T6: {p3.l, p3.h}      T7: {p3.l, p3.h}
        // 10        ...
        // ...
        // 15          T28: {p3.l, p3.h}     T29: {p3.l, p3.h}     T30: {p3.l, p3.h}     T31: {p3.l, p3.h}

        // 当前 K/V 分块的局部输出 O=P[Br,Bc]@V[Bc,d],每个片段中每个线程使用两个 32 位寄存器.
        // 不同线程持有的 R_O 结果片段布局 (m16n8k16,R_O 结果片段为 16x8):
        // 每个线程持有 o0,o1 两个 uint32_t 寄存器,每个寄存器打包两个 FP16 元素.
        // .l 表示低 16 位,.h 表示高 16 位;
        // o0=R_O[0][j][0],o1=R_O[0][j][1];图中行列号为当前片段内的行列号.
        // 行\列                0  1                  2  3                  4  5                  6  7
        // 0            T0: {o0.l, o0.h}      T1: {o0.l, o0.h}      T2: {o0.l, o0.h}      T3: {o0.l, o0.h}
        // 1            T4: {o0.l, o0.h}      T5: {o0.l, o0.h}      T6: {o0.l, o0.h}      T7: {o0.l, o0.h}
        // 2         ...
        // ...
        // 7           T28: {o0.l, o0.h}     T29: {o0.l, o0.h}     T30: {o0.l, o0.h}     T31: {o0.l, o0.h}
        // 8            T0: {o1.l, o1.h}      T1: {o1.l, o1.h}      T2: {o1.l, o1.h}      T3: {o1.l, o1.h}
        // 9            T4: {o1.l, o1.h}      T5: {o1.l, o1.h}      T6: {o1.l, o1.h}      T7: {o1.l, o1.h}
        // 10        ...
        // ...
        // 15          T28: {o1.l, o1.h}     T29: {o1.l, o1.h}     T30: {o1.l, o1.h}     T31: {o1.l, o1.h}
        uint32_t R_O[kWarpTileSeqLenP][kWarpTileHeadDimV][2];
        // 每轮计算 P@V 前清零 R_O,只保存当前 K/V 分块的局部输出.
        fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, 2>(R_O, 0);
#pragma unroll
        // 沿 Bc 方向分片计算 P[Br,Bc]@V[Bc,d].
        for (int tile_V_Bc = 0; tile_V_Bc < (Bc / kMmaAtomK); ++tile_V_Bc) {
            const int smem_sel = (tile_V_Bc) % kStage;  // 当前 V 分片所在的共享内存槽

            if constexpr (kStage > 1) {
                // 预取下一个沿 Bc 方向的 V 分片,与当前分片的 PV 计算重叠.
                if ((tile_V_Bc + 1) < (Bc / kMmaAtomK)) {
                    const int smem_sel_next = (tile_V_Bc + (kStage - 1)) % kStage;  // 下一个 V 分片写入的共享内存槽

                    {
                        // 每次 cp.async 复制 8 个 half == 16B
                        // D=128/64 时每线程搬运 8 个 half.
                        // 每线程元素数为 4 的倍数且非 8 的倍数时,使用 64 位复制.
                        constexpr int elems = kMmaAtomK * kHeadDim / kNumThreads;
                        const int ld_gmem_v_r = tile_K_seqlen * Bc + (tile_V_Bc + 1) * kMmaAtomK + tid * elems / kHeadDim;
                        const int ld_gmem_v_c = tid * elems % kHeadDim;
                        const int st_smem_v_r = tid * elems / kHeadDim;
                        const int st_smem_v_c = tid * elems % kHeadDim;
                        const half* ld_gmem_v = V + head_offset + ld_gmem_v_r * kHeadDim + ld_gmem_v_c;
                        const uint32_t st_smem_v =
                            smem_V_base_ptr + (smem_sel_next * V_tile_size + st_smem_v_r * (kHeadDim + kPadV) + st_smem_v_c) * sizeof(half);
                        if constexpr (elems % 8 == 0) {
#pragma unroll
                            for (int i = 0; i < elems; i += 8) {
                                CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
                            }
                        } else {
                            static_assert(elems % 4 == 0);
#pragma unroll
                            for (int i = 0; i < elems; i += 4) {
                                CP_ASYNC_CA(st_smem_v + i * sizeof(half), ld_gmem_v + i, 8);
                            }
                        }
                        CP_ASYNC_COMMIT_GROUP();
                    }
                }
            } else {
                {
                    // 每次 cp.async 复制 8 个 half == 16B
                    // D=128/64 时每线程搬运 8 个 half.
                    // 每线程元素数为 4 的倍数且非 8 的倍数时,使用 64 位复制.
                    constexpr int elems = kMmaAtomK * kHeadDim / kNumThreads;
                    const int ld_gmem_v_r = tile_K_seqlen * Bc + tile_V_Bc * kMmaAtomK + tid * elems / kHeadDim;
                    const int ld_gmem_v_c = tid * elems % kHeadDim;
                    const int st_smem_v_r = tid * elems / kHeadDim;
                    const int st_smem_v_c = tid * elems % kHeadDim;
                    const half* ld_gmem_v = V + head_offset + ld_gmem_v_r * kHeadDim + ld_gmem_v_c;
                    const uint32_t st_smem_v =
                        smem_V_base_ptr + (smem_sel * V_tile_size + st_smem_v_r * (kHeadDim + kPadV) + st_smem_v_c) * sizeof(half);
                    if constexpr (elems % 8 == 0) {
#pragma unroll
                        for (int i = 0; i < elems; i += 8) {
                            CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
                        }
                    } else {
                        static_assert(elems % 4 == 0);
#pragma unroll
                        for (int i = 0; i < elems; i += 4) {
                            CP_ASYNC_CA(st_smem_v + i * sizeof(half), ld_gmem_v + i, 8);
                        }
                    }
                    CP_ASYNC_COMMIT_GROUP();
                }

                // 等待当前 V 分片加载完成.
                CP_ASYNC_WAIT_GROUP(0);
                __syncthreads();
            }

            uint32_t R_V[kWarpTileHeadDimV][2];
#pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                // 每线程持有 4 个 half;前 16 个 lane 各提供一行 8 个 half 的地址,读取时转置.
                constexpr int elems = kMmaAtomK * kMmaAtomN / WARP_SIZE;
                const int ld_smem_v_r = lane_id % kMmaAtomK;
                const int ld_smem_v_c = warp_KV * (kMmaAtomN * kWarpTileHeadDimV) + j * (2 * elems);
                const uint32_t ld_smem_v = smem_V_base_ptr + (smem_sel * V_tile_size + ld_smem_v_r * (kHeadDim + kPadV) + ld_smem_v_c) * sizeof(half);
                // 使用 ldmatrix.x2.trans 将 V 的 k16n8 片段从共享内存加载到寄存器.
                LDMATRIX_X2_T(R_V[j][0], R_V[j][1], ld_smem_v);
            }
            // 所有线程完成 V 的共享内存读取后,下一个分片才可覆盖当前缓冲槽.
            if constexpr (kStage < 2) {
                __syncthreads();
            }

            {
                // R_S 由每个线程束独立持有其负责的 16 行,
                // D=64/128,Bc=64/128,每线程 R_S[1][8/16][2] 对应 R_S 的列片段 0-7/15.
                const int w = tile_V_Bc * 2;
#pragma unroll
                for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                    HMMA16816(R_O[0][j][0],
                              R_O[0][j][1],
                              R_S[0][w][0],
                              R_S[0][w][1],
                              R_S[0][w + 1][0],
                              R_S[0][w + 1][1],
                              R_V[j][0],
                              R_V[j][1],
                              R_O[0][j][0],
                              R_O[0][j][1]);
                }
            }

            if constexpr (kStage > 1) {
                // 等待预取的 V 分片写入共享内存.
                CP_ASYNC_WAIT_GROUP(kStage - 2);
                __syncthreads();
            }
        }
        __syncthreads();

        // 每处理一个 K/V 分块,对累计输出执行在线重缩放.
        // m=max(m_old,m_cur),
        {
            float block_row_max_new_0 = lane_row_max_new[0][0];
            float block_row_max_new_1 = lane_row_max_new[0][1];

            float block_row_max_old_0 = lane_block_row_max_old[0][0];
            float block_row_max_old_1 = lane_block_row_max_old[0][1];

            // 首次迭代时,max(-inf,val)=val.
            block_row_max_new_0 = max(block_row_max_old_0, block_row_max_new_0);
            block_row_max_new_1 = max(block_row_max_old_1, block_row_max_new_1);

            block_row_max_old_0 = (tile_K_seqlen > 0 ? block_row_max_old_0 : block_row_max_new_0);
            block_row_max_old_1 = (tile_K_seqlen > 0 ? block_row_max_old_1 : block_row_max_new_1);

            // O 和 l 的重缩放因子: exp(m_old-m_new).
            float rescale_o_factor_0 = __expf(block_row_max_old_0 - block_row_max_new_0);
            float rescale_o_factor_1 = __expf(block_row_max_old_1 - block_row_max_new_1);

#pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                half* t_hptr_O_0_1 = reinterpret_cast<half*>(&(R_O[0][j][0]));
                if constexpr (kOStorageAccFloat32) {
                    // O_new[Br,d]=exp(m_old-m_new)*O_old+P@V.
                    float* t_fptr_D_0_1 = reinterpret_cast<float*>(&(R_D[0][j][0]));
                    t_fptr_D_0_1[0] = __fmaf_rn(rescale_o_factor_0, t_fptr_D_0_1[0], __half2float(t_hptr_O_0_1[0]));
                    t_fptr_D_0_1[1] = __fmaf_rn(rescale_o_factor_0, t_fptr_D_0_1[1], __half2float(t_hptr_O_0_1[1]));
                    t_fptr_D_0_1[2] = __fmaf_rn(rescale_o_factor_1, t_fptr_D_0_1[2], __half2float(t_hptr_O_0_1[2]));
                    t_fptr_D_0_1[3] = __fmaf_rn(rescale_o_factor_1, t_fptr_D_0_1[3], __half2float(t_hptr_O_0_1[3]));
                } else {
                    half* t_hptr_D_0_1 = reinterpret_cast<half*>(&(R_D[0][j][0]));
                    t_hptr_D_0_1[0] = __float2half_rn(__fmaf_rn(rescale_o_factor_0, __half2float(t_hptr_D_0_1[0]), __half2float(t_hptr_O_0_1[0])));
                    t_hptr_D_0_1[1] = __float2half_rn(__fmaf_rn(rescale_o_factor_0, __half2float(t_hptr_D_0_1[1]), __half2float(t_hptr_O_0_1[1])));
                    t_hptr_D_0_1[2] = __float2half_rn(__fmaf_rn(rescale_o_factor_1, __half2float(t_hptr_D_0_1[2]), __half2float(t_hptr_O_0_1[2])));
                    t_hptr_D_0_1[3] = __float2half_rn(__fmaf_rn(rescale_o_factor_1, __half2float(t_hptr_D_0_1[3]), __half2float(t_hptr_O_0_1[3])));
                }
            }

            // 完成 O 的重缩放后,更新累计状态 m,l.
            // 先使用 m_old 和 m_new 更新每个 lane 保存的行指数和.
            float block_row_sum_old_0 = lane_block_row_sum_old[0][0];
            float block_row_sum_new_0 = lane_row_sum_new[0][0];
            float block_row_sum_old_1 = lane_block_row_sum_old[0][1];
            float block_row_sum_new_1 = lane_row_sum_new[0][1];

            // 更新指数和: l=exp(m_old-m_new)*l_old+l_new.
            // l_new --> l_old
            lane_block_row_sum_old[0][0] = (__fmaf_rn(rescale_o_factor_0, block_row_sum_old_0, block_row_sum_new_0));
            lane_block_row_sum_old[0][1] = (__fmaf_rn(rescale_o_factor_1, block_row_sum_old_1, block_row_sum_new_1));

            // 更新每个 lane 保存的累计行最大值. m_new --> m_old
            lane_block_row_max_old[0][0] = block_row_max_new_0;
            lane_block_row_max_old[0][1] = block_row_max_new_1;
        }
    }
    __syncthreads();

    // 最终归一化: O_output=(1/l_final)*O_final.
    // 在 R_D 中原地缩放并打包为 FP16,为输出写回做准备.
    {
        float rescale_factor_0 = __frcp_rn(lane_block_row_sum_old[0][0]);
        float rescale_factor_1 = __frcp_rn(lane_block_row_sum_old[0][1]);
#pragma unroll
        for (int j = 0; j < kWarpTileHeadDimV; ++j) {
            if constexpr (kOStorageAccFloat32) {
                // 在寄存器中归一化,FP32 存储分支同时转为 half,供后续协同写回.
                float* t_fptr_D_0_1 = reinterpret_cast<float*>(&(R_D[0][j][0]));
                half* t_hptr_D_0_1 = reinterpret_cast<half*>(&(R_D[0][j][0]));
                t_hptr_D_0_1[0] = __float2half_rn(rescale_factor_0 * t_fptr_D_0_1[0]);
                t_hptr_D_0_1[1] = __float2half_rn(rescale_factor_0 * t_fptr_D_0_1[1]);
                t_hptr_D_0_1[2] = __float2half_rn(rescale_factor_1 * t_fptr_D_0_1[2]);
                t_hptr_D_0_1[3] = __float2half_rn(rescale_factor_1 * t_fptr_D_0_1[3]);
            } else {
                half* t_hptr_D_0_1 = reinterpret_cast<half*>(&(R_D[0][j][0]));
                t_hptr_D_0_1[0] = __float2half_rn(rescale_factor_0 * __half2float(t_hptr_D_0_1[0]));
                t_hptr_D_0_1[1] = __float2half_rn(rescale_factor_0 * __half2float(t_hptr_D_0_1[1]));
                t_hptr_D_0_1[2] = __float2half_rn(rescale_factor_1 * __half2float(t_hptr_D_0_1[2]));
                t_hptr_D_0_1[3] = __float2half_rn(rescale_factor_1 * __half2float(t_hptr_D_0_1[3]));
            }
        }
    }

    {
#pragma unroll
        for (int j = 0; j < kWarpTileHeadDimV; ++j) {
            // 输出收尾: 使用 st_regs_o 收集线程束内的数据,拼接后写回全局内存.
            uint32_t st_regs_o[2][4];
            st_regs_o[0][0] = R_D[0][j][0];
            st_regs_o[1][0] = R_D[0][j][1];
            // 每组 4 个 lane
            st_regs_o[0][1] = __shfl_sync((0xffffffff), R_D[0][j][0], lane_id + 1, 4);
            st_regs_o[0][2] = __shfl_sync((0xffffffff), R_D[0][j][0], lane_id + 2, 4);
            st_regs_o[0][3] = __shfl_sync((0xffffffff), R_D[0][j][0], lane_id + 3, 4);
            st_regs_o[1][1] = __shfl_sync((0xffffffff), R_D[0][j][1], lane_id + 1, 4);
            st_regs_o[1][2] = __shfl_sync((0xffffffff), R_D[0][j][1], lane_id + 2, 4);
            st_regs_o[1][3] = __shfl_sync((0xffffffff), R_D[0][j][1], lane_id + 3, 4);

            // 每线程提供 4 个 half(两行各 2 个); 每组 4 个 lane 的首线程收集(8个half)后写回.
            if (lane_id % 4 == 0) {
                constexpr int elems = kMmaAtomM * kMmaAtomN / WARP_SIZE;
                const int st_gmem_o_r = Q_tile_id * Br + warp_QP * (kMmaAtomM * kWarpTileSeqLenP) + lane_id / 4;
                const int st_gmem_o_c = warp_KV * (kMmaAtomN * kWarpTileHeadDimV) + j * (2 * elems);
                half* st_gmem_o = O + head_offset + st_gmem_o_r * kHeadDim + st_gmem_o_c;
                // st.global.v4: 以 128 位向量写回 O[Br,d]
                LDST128BITS(st_gmem_o[0]) = LDST128BITS(st_regs_o[0][0]);
                LDST128BITS(st_gmem_o[(kMmaAtomM / 2) * kHeadDim]) = LDST128BITS(st_regs_o[1][0]);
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
// Q 与 K/V 的注意力头数相同
// Q 与 K/V 的序列长度相同
static void run_stage(half* q, half* k, half* v, half* o, half* host_o, const float* ref, int B, int H, int N, int samples, uint64_t hash) {
    size_t count = size_t(B) * H * N * D, bytes = count * sizeof(half);
    constexpr int stage = S;
    constexpr int q_warps = D < 128 ? 4 : 8;             // D=64/128 时,QK/PV 分别使用 4/8 个线程束
    constexpr int k_values = D < 128 ? 8 : 16;           // D=64/128 分别计算 8/16 个片段
    constexpr int Br = 16 * q_warps, Bc = 8 * k_values;  // D=64/128 时,Br=Bc=64/128.
    constexpr int threads = 32 * q_warps;                // D=64/128 时,线程数为 128/256

    // 当前 padQ/K/V=8;
    // D=128 时 stage=1/2 分别占 12/24 KiB,
    // D=64 时 stage=1/2 分别占 6/12 KiB.
    constexpr int dynamic_smem = std::max(S * (Br + Bc) * 24, S * 16 * (D + 8)) * sizeof(half);

    // 为当前实例申请所需动态共享内存上限.
    check(cudaFuncSetAttribute(
        flash_attn_mma_stages_split_q_tiling_qk_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        dynamic_smem));
    check(cudaMemset(o, 0xff, bytes));
    flash_attn_mma_stages_split_q_tiling_qk_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>
        <<<dim3(N / Br, B * H), threads, dynamic_smem>>>(q, k, v, o, N, H);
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
    for (int i = 0; i < 5; ++i) {
        flash_attn_mma_stages_split_q_tiling_qk_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>
            <<<dim3(N / Br, B * H), threads, dynamic_smem>>>(q, k, v, o, N, H);
    }
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    float times[5];
    for (int round = 0; round < 5; ++round) {
        check(cudaEventRecord(start));
        for (int i = 0; i < 20; ++i) {
            flash_attn_mma_stages_split_q_tiling_qk_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>
                <<<dim3(N / Br, B * H), threads, dynamic_smem>>>(q, k, v, o, N, H);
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
    check(cudaFuncGetAttributes(
        &attributes,
        flash_attn_mma_stages_split_q_tiling_qk_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>));
    int blocks;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks,
        flash_attn_mma_stages_split_q_tiling_qk_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>,
        threads,
        dynamic_smem));
    printf(
        "RESULT "
        "{\"kernel\":\"fa2_tiling_qk\",\"B\":%d,\"H\":%d,\"N\":%d,\"D\":%d,\"stage\":%d,\"event_ms\":%.9g,\"correct\":true,\"max_abs\":%.9g,\"rel_"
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
    if (B < 1 || H < 1 || N < 128 || N % 128 || (D != 64 && D != 128) || stage < 0 || stage > 2) {
        fprintf(stderr, "Require B,H>0, N>=128 multiple of 128, D=64/128, stage=0/1/2\n");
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

    // 每个批次和注意力头:N<=256 检查全部行,否则均匀选取 8 行(含首尾).
    int samples = N <= 256 ? N : 8;
    float* ref = (float*)malloc(size_t(B) * H * samples * D * sizeof(float));
    if (!q || !k || !v || !out || !ref) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }
    fa2_fill_inputs(q, k, v, count, seed);
    uint64_t hash = fa2_input_hash(q, k, v, count);
    printf("device=%d name=%s cc=%d%d B=%d H=%d N=%d D=%d kernel=fa2_tiling_qk dtype=fp16 mma_acc=fp16 output_acc=fp32 seed=%u input_hash=%016llx\n",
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
