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

#define CP_ASYNC_CA(dst, src, bytes) asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(static_cast<uint32_t>(dst)), "l"(src), "n"(bytes))

template <typename T, int M>
__device__ inline void fill_1D_regs(T (&R)[M], T val) {
#pragma unroll
    for (int i = 0; i < M; ++i) R[i] = val;
}

template <const int kHeadDim,
          const int kMmaAtomM,
          const int kMmaAtomN,
          const int kMmaAtomK,
          const int kMmaTileSeqLenQ,
          const int kMmaTileSeqLenK,
          const int kMmaTileSeqLenP,
          const int kMmaTileHeadDimV,
          const int kWarpTileSeqLenQ,
          const int kWarpTileSeqLenK,
          const int kWarpTileSeqLenP,
          const int kWarpTileHeadDimV,
          const int kOStorageAccFloat32,
          const int kStage,
          const int kPadQ,
          const int kPadK,
          const int kPadV>
__global__ void __launch_bounds__(WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK)
    flash_attn_mma_stages_split_q_shared_qkv_prefetch_kernel(half* Q, half* K, half* V, half* O, int QKV_seqlen, int QKV_head) {
    constexpr int Br = kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ;
    constexpr int Bc = kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK;

    static_assert(kMmaAtomM == 16 && kMmaAtomN == 8 && kMmaAtomK == 16);
    static_assert(kMmaTileSeqLenQ <= 8 && kMmaTileSeqLenK == 1);
    static_assert(kMmaTileSeqLenP <= 8 && kMmaTileHeadDimV == 1);
    static_assert(kWarpTileSeqLenQ == 1 && kWarpTileSeqLenK <= 16);
    static_assert(kWarpTileSeqLenP == 1 && kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV)));
    static_assert(kOStorageAccFloat32 == 0 || kOStorageAccFloat32 == 1);
    static_assert(kStage > 0 && kStage < 3);
    static_assert(kPadQ >= 0 && kPadQ % 8 == 0);
    static_assert(kPadK >= 0 && kPadK % 8 == 0);
    static_assert(kPadV >= 0 && kPadV % 8 == 0);
    static_assert(Br >= Bc);
    static_assert(kHeadDim <= 512, "shared_qkv only support headdim<=512");
    static_assert(kHeadDim >= 32, "shared_qkv only support headdim>=32");
    static_assert(kHeadDim % kMmaAtomK == 0);
    static_assert(Bc % kMmaAtomK == 0);

    constexpr int kNumThreads = WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK;

    const int QKV_batch_id = blockIdx.y / QKV_head;
    const int QKV_head_id = blockIdx.y % QKV_head;
    const int Q_tile_id = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane_id = tid % WARP_SIZE;
    const int warp_QP = tid / WARP_SIZE;
    const int head_offset = (QKV_batch_id * QKV_head + QKV_head_id) * QKV_seqlen * kHeadDim;

    extern __shared__ half smem[];
    const uint32_t smem_Q_base_ptr = __cvta_generic_to_shared(smem);

    {
        constexpr int elems = Br * kHeadDim / kNumThreads;
        const int ld_gmem_q_r = Q_tile_id * Br + tid * elems / kHeadDim;
        const int ld_gmem_q_c = tid * elems % kHeadDim;
        if (ld_gmem_q_r >= QKV_seqlen) return;
        const int st_smem_q_r = tid * elems / kHeadDim;
        const int st_smem_q_c = tid * elems % kHeadDim;
        const half* ld_gmem_q = Q + head_offset + ld_gmem_q_r * kHeadDim + ld_gmem_q_c;
        const uint32_t st_smem_q = smem_Q_base_ptr + (st_smem_q_r * (kHeadDim + kPadQ) + st_smem_q_c) * sizeof(half);
#pragma unroll
        for (int i = 0; i < elems; i += 8) {
            CP_ASYNC_CG(st_smem_q + i * sizeof(half), ld_gmem_q + i, 16);
        }
        CP_ASYNC_COMMIT_GROUP();
    }

    uint32_t R_Q[(kHeadDim / kMmaAtomK)][kWarpTileSeqLenQ][4];

    {
        CP_ASYNC_WAIT_GROUP(0);
        __syncthreads();
#pragma unroll
        for (int tile_K_d = 0; tile_K_d < (kHeadDim / kMmaAtomK); ++tile_K_d) {
#pragma unroll
            for (int i = 0; i < kWarpTileSeqLenQ; ++i) {
                constexpr int elems = kMmaAtomM * kMmaAtomK / WARP_SIZE;
                const int ld_smem_q_r = warp_QP * (kMmaAtomM * kWarpTileSeqLenQ) + i * kMmaAtomM + lane_id % kMmaAtomM;
                const int ld_smem_q_c = tile_K_d * kMmaAtomK + (lane_id / kMmaAtomM) * elems;
                const uint32_t ld_smem_q = smem_Q_base_ptr + (ld_smem_q_r * (kHeadDim + kPadQ) + ld_smem_q_c) * sizeof(half);
                LDMATRIX_X4(R_Q[tile_K_d][i][0], R_Q[tile_K_d][i][1], R_Q[tile_K_d][i][2], R_Q[tile_K_d][i][3], ld_smem_q);
            }
        }
        __syncthreads();
    }

    constexpr int K_tile_size = Bc * (kHeadDim + kPadK);
    constexpr bool kCanPrefetchKVg2s = (kStage == 2);
    const uint32_t smem_K_base_ptr = __cvta_generic_to_shared(smem);
    const uint32_t smem_V_base_ptr = __cvta_generic_to_shared(smem + (kCanPrefetchKVg2s ? K_tile_size : 0));

    float lane_block_row_max_old[kWarpTileSeqLenQ][2];
    float lane_block_row_sum_local[kWarpTileSeqLenQ][2];
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_block_row_max_old, -INFINITY);
    fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_block_row_sum_local, 0.0f);

    uint32_t R_D[kWarpTileSeqLenP][kWarpTileHeadDimV][(kOStorageAccFloat32) ? 4 : 2];
    fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, ((kOStorageAccFloat32) ? 4 : 2)>(R_D, 0);

    const int Tc = div_ceil(QKV_seqlen, Bc);
#pragma unroll 1
    for (int tile_K_seqlen = 0; tile_K_seqlen < Tc; ++tile_K_seqlen) {
        if constexpr (kCanPrefetchKVg2s) {
            if (tile_K_seqlen == 0) {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_k_r = tile_K_seqlen * Bc + tid * elems / kHeadDim;
                const int ld_gmem_k_c = tid * elems % kHeadDim;
                const int st_smem_k_r = tid * elems / kHeadDim;
                const int st_smem_k_c = tid * elems % kHeadDim;
                const half* ld_gmem_k = K + head_offset + ld_gmem_k_r * kHeadDim + ld_gmem_k_c;
                const uint32_t st_smem_k =
                    smem_K_base_ptr + (st_smem_k_r * (kHeadDim + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                }
                CP_ASYNC_COMMIT_GROUP();

                CP_ASYNC_WAIT_GROUP(0);
                __syncthreads();
            }

            {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_v_r = tile_K_seqlen * Bc + tid * elems / kHeadDim;
                const int ld_gmem_v_c = tid * elems % kHeadDim;
                const int st_smem_v_r = tid * elems / kHeadDim;
                const int st_smem_v_c = tid * elems % kHeadDim;
                const half* ld_gmem_v = V + head_offset + ld_gmem_v_r * kHeadDim + ld_gmem_v_c;
                const uint32_t st_smem_v = smem_V_base_ptr + (st_smem_v_r * (kHeadDim + kPadV) + st_smem_v_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
                }
                CP_ASYNC_COMMIT_GROUP();
            }
        } else {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_k_r = tile_K_seqlen * Bc + tid * elems / kHeadDim;
            const int ld_gmem_k_c = tid * elems % kHeadDim;
            const int st_smem_k_r = tid * elems / kHeadDim;
            const int st_smem_k_c = tid * elems % kHeadDim;
            const half* ld_gmem_k = K + head_offset + ld_gmem_k_r * kHeadDim + ld_gmem_k_c;
            const uint32_t st_smem_k =
                smem_K_base_ptr + (st_smem_k_r * (kHeadDim + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
            for (int i = 0; i < elems; i += 8) {
                CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
            }
            CP_ASYNC_COMMIT_GROUP();

            CP_ASYNC_WAIT_GROUP(0);
            __syncthreads();
        }

        uint32_t R_S[kWarpTileSeqLenQ][kWarpTileSeqLenK][2];
        fill_3D_regs<uint32_t, kWarpTileSeqLenQ, kWarpTileSeqLenK, 2>(R_S, 0);
        {
            uint32_t R_K[2][kWarpTileSeqLenK][2];
#pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                constexpr int elems = kMmaAtomN * kMmaAtomK / WARP_SIZE;
                const int ld_smem_k_r = j * kMmaAtomN + lane_id % kMmaAtomN;
                const int ld_smem_k_c = ((lane_id / kMmaAtomN) % 2) * (2 * elems);
                const uint32_t ld_smem_k = smem_K_base_ptr + (ld_smem_k_r * (kHeadDim + kPadK) + ld_smem_k_c) * sizeof(half);
                LDMATRIX_X2(R_K[0][j][0], R_K[0][j][1], ld_smem_k);
            }
#pragma unroll
            for (int tile_K_d = 0; tile_K_d < kHeadDim / kMmaAtomK; ++tile_K_d) {
                if (tile_K_d + 1 < kHeadDim / kMmaAtomK) {
#pragma unroll
                    for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                        constexpr int elems = kMmaAtomN * kMmaAtomK / WARP_SIZE;
                        const int ld_smem_k_r = j * kMmaAtomN + lane_id % kMmaAtomN;
                        const int ld_smem_k_c = (tile_K_d + 1) * kMmaAtomK + ((lane_id / kMmaAtomN) % 2) * (2 * elems);
                        const uint32_t ld_smem_k = smem_K_base_ptr + (ld_smem_k_r * (kHeadDim + kPadK) + ld_smem_k_c) * sizeof(half);
                        LDMATRIX_X2(R_K[(tile_K_d + 1) % 2][j][0], R_K[(tile_K_d + 1) % 2][j][1], ld_smem_k);
                    }
                }
#pragma unroll
                for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                    HMMA16816(R_S[0][j][0], R_S[0][j][1],
                              R_Q[tile_K_d][0][0], R_Q[tile_K_d][0][1], R_Q[tile_K_d][0][2], R_Q[tile_K_d][0][3],
                              R_K[tile_K_d % 2][j][0], R_K[tile_K_d % 2][j][1], R_S[0][j][0], R_S[0][j][1]);
                }
            }
        }
        __syncthreads();

        if constexpr (!kCanPrefetchKVg2s) {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_v_r = tile_K_seqlen * Bc + tid * elems / kHeadDim;
            const int ld_gmem_v_c = tid * elems % kHeadDim;
            const int st_smem_v_r = tid * elems / kHeadDim;
            const int st_smem_v_c = tid * elems % kHeadDim;
            const half* ld_gmem_v = V + head_offset + ld_gmem_v_r * kHeadDim + ld_gmem_v_c;
            const uint32_t st_smem_v = smem_V_base_ptr + (st_smem_v_r * (kHeadDim + kPadV) + st_smem_v_c) * sizeof(half);
#pragma unroll
            for (int i = 0; i < elems; i += 8) {
                CP_ASYNC_CG(st_smem_v + i * sizeof(half), ld_gmem_v + i, 16);
            }
            CP_ASYNC_COMMIT_GROUP();
        }

        if constexpr (kCanPrefetchKVg2s) {
            if ((tile_K_seqlen + 1) < Tc) {
                constexpr int elems = Bc * kHeadDim / kNumThreads;
                const int ld_gmem_k_r = (tile_K_seqlen + 1) * Bc + tid * elems / kHeadDim;
                const int ld_gmem_k_c = tid * elems % kHeadDim;
                const int st_smem_k_r = tid * elems / kHeadDim;
                const int st_smem_k_c = tid * elems % kHeadDim;
                const half* ld_gmem_k = K + head_offset + ld_gmem_k_r * kHeadDim + ld_gmem_k_c;
                const uint32_t st_smem_k =
                    smem_K_base_ptr + (st_smem_k_r * (kHeadDim + kPadK) + st_smem_k_c) * sizeof(half);
#pragma unroll
                for (int i = 0; i < elems; i += 8) {
                    CP_ASYNC_CG(st_smem_k + i * sizeof(half), ld_gmem_k + i, 16);
                }
                CP_ASYNC_COMMIT_GROUP();
            }
        }

        const float scale = 1.0f / sqrt((float)kHeadDim);

        float lane_row_max_new[kWarpTileSeqLenQ][2];
        fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_row_max_new, -INFINITY);

        {
#pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                half* t_hptr_S_0_1 = reinterpret_cast<half*>(&(R_S[0][j][0]));
                float tmp_max_0 = __half2float(__hmax(t_hptr_S_0_1[0], t_hptr_S_0_1[1])) * scale;
                float tmp_max_1 = __half2float(__hmax(t_hptr_S_0_1[2], t_hptr_S_0_1[3])) * scale;
                lane_row_max_new[0][0] = max(lane_row_max_new[0][0], tmp_max_0);
                lane_row_max_new[0][1] = max(lane_row_max_new[0][1], tmp_max_1);
            }

            lane_row_max_new[0][0] = warp_reduce_max<float, 4>(lane_row_max_new[0][0]);
            lane_row_max_new[0][1] = warp_reduce_max<float, 4>(lane_row_max_new[0][1]);
        }

        float lane_row_sum_local[kWarpTileSeqLenQ][2];
        fill_2D_regs<float, kWarpTileSeqLenQ, 2>(lane_row_sum_local, 0.0f);

        {
            float block_row_max_new_0 = lane_row_max_new[0][0];
            float block_row_max_new_1 = lane_row_max_new[0][1];
            float block_row_max_old_0 = lane_block_row_max_old[0][0];
            float block_row_max_old_1 = lane_block_row_max_old[0][1];

            block_row_max_new_0 = max(block_row_max_old_0, block_row_max_new_0);
            block_row_max_new_1 = max(block_row_max_old_1, block_row_max_new_1);
#pragma unroll
            for (int j = 0; j < kWarpTileSeqLenK; ++j) {
                half* t_hptr_S_0_1 = reinterpret_cast<half*>(&(R_S[0][j][0]));

                float4 t_reg_S_0_1;
                t_reg_S_0_1.x = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[0]), scale, -block_row_max_new_0));
                t_reg_S_0_1.y = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[1]), scale, -block_row_max_new_0));
                t_reg_S_0_1.z = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[2]), scale, -block_row_max_new_1));
                t_reg_S_0_1.w = __expf(__fmaf_rn(__half2float(t_hptr_S_0_1[3]), scale, -block_row_max_new_1));
                lane_row_sum_local[0][0] += (t_reg_S_0_1.x + t_reg_S_0_1.y);
                lane_row_sum_local[0][1] += (t_reg_S_0_1.z + t_reg_S_0_1.w);

                t_hptr_S_0_1[0] = __float2half_rn(t_reg_S_0_1.x);
                t_hptr_S_0_1[1] = __float2half_rn(t_reg_S_0_1.y);
                t_hptr_S_0_1[2] = __float2half_rn(t_reg_S_0_1.z);
                t_hptr_S_0_1[3] = __float2half_rn(t_reg_S_0_1.w);
            }
        }

        if constexpr (kCanPrefetchKVg2s) {
            if ((tile_K_seqlen + 1) < Tc) {
                CP_ASYNC_WAIT_GROUP(1);
            } else {
                CP_ASYNC_WAIT_GROUP(0);
            }
        } else {
            CP_ASYNC_WAIT_GROUP(0);
        }
        __syncthreads();

        uint32_t R_O[kWarpTileSeqLenP][kWarpTileHeadDimV][2];

        fill_3D_regs<uint32_t, kWarpTileSeqLenP, kWarpTileHeadDimV, 2>(R_O, 0);

        {
            uint32_t R_V[2][kWarpTileHeadDimV][2];
#pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                constexpr int elems = kMmaAtomK * kMmaAtomN / WARP_SIZE;
                const int ld_smem_v_r = lane_id % kMmaAtomK;
                const int ld_smem_v_c = j * (2 * elems);
                const uint32_t ld_smem_v = smem_V_base_ptr + (ld_smem_v_r * (kHeadDim + kPadV) + ld_smem_v_c) * sizeof(half);
                LDMATRIX_X2_T(R_V[0][j][0], R_V[0][j][1], ld_smem_v);
            }
#pragma unroll
            for (int tile_V_Bc = 0; tile_V_Bc < Bc / kMmaAtomK; ++tile_V_Bc) {
                if (tile_V_Bc + 1 < Bc / kMmaAtomK) {
#pragma unroll
                    for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                        constexpr int elems = kMmaAtomK * kMmaAtomN / WARP_SIZE;
                        const int ld_smem_v_r = (tile_V_Bc + 1) * kMmaAtomK + lane_id % kMmaAtomK;
                        const int ld_smem_v_c = j * (2 * elems);
                        const uint32_t ld_smem_v = smem_V_base_ptr + (ld_smem_v_r * (kHeadDim + kPadV) + ld_smem_v_c) * sizeof(half);
                        LDMATRIX_X2_T(R_V[(tile_V_Bc + 1) % 2][j][0], R_V[(tile_V_Bc + 1) % 2][j][1], ld_smem_v);
                    }
                }
#pragma unroll
                for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                    HMMA16816(R_O[0][j][0], R_O[0][j][1],
                              R_S[0][tile_V_Bc * 2][0], R_S[0][tile_V_Bc * 2][1],
                              R_S[0][tile_V_Bc * 2 + 1][0], R_S[0][tile_V_Bc * 2 + 1][1],
                              R_V[tile_V_Bc % 2][j][0], R_V[tile_V_Bc % 2][j][1], R_O[0][j][0], R_O[0][j][1]);
                }
            }
        }
        __syncthreads();

        {
            float block_row_max_new_0 = lane_row_max_new[0][0];
            float block_row_max_new_1 = lane_row_max_new[0][1];
            float block_row_max_old_0 = lane_block_row_max_old[0][0];
            float block_row_max_old_1 = lane_block_row_max_old[0][1];

            block_row_max_new_0 = max(block_row_max_old_0, block_row_max_new_0);
            block_row_max_new_1 = max(block_row_max_old_1, block_row_max_new_1);

            block_row_max_old_0 = (tile_K_seqlen > 0 ? block_row_max_old_0 : block_row_max_new_0);
            block_row_max_old_1 = (tile_K_seqlen > 0 ? block_row_max_old_1 : block_row_max_new_1);

            float rescale_o_factor_0 = __expf(block_row_max_old_0 - block_row_max_new_0);
            float rescale_o_factor_1 = __expf(block_row_max_old_1 - block_row_max_new_1);
#pragma unroll
            for (int j = 0; j < kWarpTileHeadDimV; ++j) {
                half* t_hptr_O_0_1 = reinterpret_cast<half*>(&(R_O[0][j][0]));
                if constexpr (kOStorageAccFloat32) {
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

            float block_row_sum_old_0 = lane_block_row_sum_local[0][0];
            float block_row_sum_new_0 = lane_row_sum_local[0][0];
            float block_row_sum_old_1 = lane_block_row_sum_local[0][1];
            float block_row_sum_new_1 = lane_row_sum_local[0][1];

            lane_block_row_sum_local[0][0] = (__fmaf_rn(rescale_o_factor_0, block_row_sum_old_0, block_row_sum_new_0));
            lane_block_row_sum_local[0][1] = (__fmaf_rn(rescale_o_factor_1, block_row_sum_old_1, block_row_sum_new_1));

            lane_block_row_max_old[0][0] = block_row_max_new_0;
            lane_block_row_max_old[0][1] = block_row_max_new_1;
        }

        if constexpr (kCanPrefetchKVg2s) {
            if ((tile_K_seqlen + 1) < Tc) {
                CP_ASYNC_WAIT_GROUP(0);
                __syncthreads();
            }
        }
    }
    __syncthreads();

    {
        const float row_sum_0 = warp_reduce_sum<float, 4>(lane_block_row_sum_local[0][0]);
        const float rescale_factor_0 = __frcp_rn(row_sum_0);
        const float row_sum_1 = warp_reduce_sum<float, 4>(lane_block_row_sum_local[0][1]);
        const float rescale_factor_1 = __frcp_rn(row_sum_1);
#pragma unroll
        for (int j = 0; j < kWarpTileHeadDimV; ++j) {
            if constexpr (kOStorageAccFloat32) {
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
            uint32_t R_store[2][4];
            R_store[0][0] = R_D[0][j][0];
            R_store[1][0] = R_D[0][j][1];
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                R_store[0][i] = __shfl_sync(0xffffffff, R_D[0][j][0], lane_id + i, 4);
                R_store[1][i] = __shfl_sync(0xffffffff, R_D[0][j][1], lane_id + i, 4);
            }
            if (lane_id % 4 == 0) {
                constexpr int elems = kMmaAtomM * kMmaAtomN / WARP_SIZE;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int st_gmem_o_r = Q_tile_id * Br + warp_QP * (kMmaAtomM * kWarpTileSeqLenP) + lane_id / 4 + i * (kMmaAtomM / 2);
                    const int st_gmem_o_c = j * (2 * elems);
                    half* st_gmem_o = O + head_offset + st_gmem_o_r * kHeadDim + st_gmem_o_c;
                    LDST128BITS(st_gmem_o[0]) = LDST128BITS(R_store[i][0]);
                }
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
template <int D, int S>

static void run_stage(half* q, half* k, half* v, half* o, half* host_o, const float* ref, int B, int H, int N, int samples, uint64_t hash) {
    size_t count = size_t(B) * H * N * D, bytes = count * sizeof(half);
    constexpr int stage = S;
    constexpr int q_warps = 8;
    constexpr int k_values = 8;
    constexpr int Br = 16 * q_warps, Bc = 8 * k_values;
    constexpr int threads = 32 * q_warps;

    constexpr int dynamic_smem = std::max(Br * (D + 8), S * Bc * (D + 8)) * sizeof(half);

    check(cudaFuncSetAttribute(
        flash_attn_mma_stages_split_q_shared_qkv_prefetch_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        dynamic_smem));
    check(cudaMemset(o, 0xff, bytes));
    flash_attn_mma_stages_split_q_shared_qkv_prefetch_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>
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
    float times[5];
    for (int i = 0; i < 5; ++i) {
        flash_attn_mma_stages_split_q_shared_qkv_prefetch_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>
            <<<dim3(N / Br, B * H), threads, dynamic_smem>>>(q, k, v, o, N, H);
    }
    check(cudaDeviceSynchronize());
    check(cudaGetLastError());
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int round = 0; round < 5; ++round) {
        check(cudaEventRecord(start));
        for (int i = 0; i < 20; ++i) {
            flash_attn_mma_stages_split_q_shared_qkv_prefetch_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>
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
        flash_attn_mma_stages_split_q_shared_qkv_prefetch_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>));
    int blocks;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks,
        flash_attn_mma_stages_split_q_shared_qkv_prefetch_kernel<D, 16, 8, 16, q_warps, 1, q_warps, 1, 1, k_values, 1, D / 8, 1, S, 8, 8, 8>,
        threads,
        dynamic_smem));
    printf(
        "RESULT "
        "{\"kernel\":\"fa2_share_qkv_prefetch\",\"B\":%d,\"H\":%d,\"N\":%d,\"D\":%d,\"stage\":%d,\"event_ms\":%.9g,\"correct\":true,\"max_abs\":%.9g,\"rel_"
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

    int samples = N <= 256 ? N : 8;
    float* ref = (float*)malloc(size_t(B) * H * samples * D * sizeof(float));
    if (!q || !k || !v || !out || !ref) {
        fprintf(stderr, "malloc failed\n");
        return 1;
    }
    fa2_fill_inputs(q, k, v, count, seed);
    uint64_t hash = fa2_input_hash(q, k, v, count);
    printf("device=%d name=%s cc=%d%d B=%d H=%d N=%d D=%d kernel=fa2_share_qkv_prefetch dtype=fp16 mma_acc=fp16 output_acc=fp32 seed=%u input_hash=%016llx\n",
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
