#pragma once
#include "fa3_hopper_primitives.cuh"

#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory")

namespace fa3_ws {
using namespace fa3;

// Packed Q/K/V 按 cu_seqlens 寻址；paged KV 由 block_table 把逻辑 page 映射到物理 page。
struct Params {
    const void* K;
    const void* V;
    void* O;
    float* LSE;
    float* partial;
    float* partial_lse;
    const int* cu_q;
    const int* cu_k;
    const int* used_k;
    const int* page_table;
    int* metadata;
    const float* q_descale;
    const float* k_descale;
    const float* v_descale;
    int batch, heads, sq, sk, total_q, total_k, page_size, num_pages, pages_per_batch, splits;
    int causal;
    int window_left, window_right;
    float softcap;
    const void* Knew;
    const void* Vnew;
    int new_len;
    int pingpong;
    int v_colmajor;
};

template <typename T>
constexpr int P_REGS = Bc / (sizeof(T) == 1 ? 32 : 16);

template <typename T, int TileM>
__device__ __forceinline__ void issue_qk(float (&R_S)[64], const T* Q_smem, const T* K_smem, int consumer) {
    constexpr bool fp8 = sizeof(T) == 1;
    constexpr int kMmaK = fp8 ? 32 : 16;
    WGMMA_FENCE_ACC(R_S);
    WGMMA_FENCE();
#pragma unroll
    for (int k = 0; k < D; k += kMmaK) {
        const int ld_smem_q_r = consumer * Br, ld_smem_q_c = k, ld_smem_k_c = k;
        const uint64_t desc_q = kmajor_desc<T, TileM>(Q_smem + ld_smem_q_r * (128 / sizeof(T)), ld_smem_q_c);
        const uint64_t desc_k = kmajor_desc<T, Bc>(K_smem, ld_smem_k_c);
        if constexpr (fp8) WGMMA_M64N128K32_FP8_SS(R_S, desc_q, desc_k);
        else WGMMA_M64N128K16_FP16_SS(R_S, desc_q, desc_k);
    }
    WGMMA_COMMIT();
}

template <typename T>
__device__ __forceinline__ void pack_p(const float (&R_S)[64], uint32_t (&R_P)[P_REGS<T>][4], int lane_id) {
    constexpr bool fp8 = sizeof(T) == 1;
#pragma unroll
    for (int i = 0; i < P_REGS<T>; ++i) {
        const int j = i * (fp8 ? 16 : 8);
        if constexpr (fp8) {
            const int lane4 = lane_id % 4;
            R_P[i][0] = pack_fp8_quad(R_S[j], R_S[j+1], R_S[j+4], R_S[j+5], lane4);
            R_P[i][1] = pack_fp8_quad(R_S[j+2], R_S[j+3], R_S[j+6], R_S[j+7], lane4);
            R_P[i][2] = pack_fp8_quad(R_S[j+8], R_S[j+9], R_S[j+12], R_S[j+13], lane4);
            R_P[i][3] = pack_fp8_quad(R_S[j+10], R_S[j+11], R_S[j+14], R_S[j+15], lane4);
        } else {
            R_P[i][0] = pack_fp16(R_S[j], R_S[j+1]);
            R_P[i][1] = pack_fp16(R_S[j+2], R_S[j+3]);
            R_P[i][2] = pack_fp16(R_S[j+4], R_S[j+5]);
            R_P[i][3] = pack_fp16(R_S[j+6], R_S[j+7]);
        }
    }
}

template <typename T>
__device__ __forceinline__ void issue_pv(float (&R_O)[64], const uint32_t (&R_P)[P_REGS<T>][4], const T* V_smem) {
    constexpr bool fp8 = sizeof(T) == 1;
    constexpr int kMmaK = fp8 ? 32 : 16;
    WGMMA_FENCE_ACC(R_O);
    WGMMA_FENCE();
#pragma unroll
    for (int i = 0; i < P_REGS<T>; ++i) {
        const int ld_smem_v_r = i * kMmaK, ld_smem_v_c = 0;
        if constexpr (fp8) {
            const uint64_t desc_v = kmajor_desc<T, D>(V_smem, ld_smem_v_r);
            WGMMA_M64N128K32_FP8_RS(R_O, R_P[i], desc_v);
        } else {
            const uint64_t desc_v = descriptor(V_smem + ld_smem_v_r * (128 / sizeof(T)) + ld_smem_v_c, Bc * 128);
            WGMMA_M64N128K16_FP16_RS(R_O, R_P[i], desc_v);
        }
    }
    WGMMA_COMMIT();
}

__device__ __forceinline__ float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <typename T, bool Mask>
__device__ __forceinline__ void softmax_tile(float (&R_S)[64], float (&m)[2], float (&l)[2],
                                             float (&rescale)[2], int q_row, int k_row, int c,
                                             int sq, int sk, const Params& p, float scale_log2) {
    constexpr float p_offset = sizeof(T) == 1 ? 8.f : 0.f;
    const float cap_log2 = p.softcap * kLog2E;
    const float inv_cap = cap_log2 > 0.f ? 1.f / cap_log2 : 0.f;
#pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int logical_q = q_row + row * 8;
        if (logical_q >= sq) {
            // 小 M decode 的未使用 Q 行仍参加 WGMMA，但无需对其做 Softmax。
            // 四 lane 一起跳过该行；将 P 置零保证 PV 的输入完整。
#pragma unroll
            for (int j=0;j<Bc/8;++j) {
                const int f=j*4+row*2;
                R_S[f]=0.f; R_S[f+1]=0.f;
            }
            rescale[row]=0.f;
            continue;
        }
        const unsigned row_mask=0xfu << ((threadIdx.x % 32) & ~3);
        const int diagonal = logical_q + sk - sq;
        float max_part[4] = {m[row], m[row], m[row], m[row]};
#pragma unroll
        for (int j = 0; j < Bc / 8; ++j) {
            const int col = k_row + j * 8 + c, f = j * 4 + row * 2;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float score = R_S[f + e] * scale_log2;
                if constexpr (Mask) {
                    if (p.softcap > 0.f) score = cap_log2 * tanh_approx(score * inv_cap);
                    const int key = col + e;
                    const bool allowed = key < sk && (!p.causal || key <= diagonal) &&
                                         (p.window_left < 0 || key >= diagonal - p.window_left) &&
                                         (p.window_right < 0 || key <= diagonal + p.window_right);
                    score = allowed ? score : -INFINITY;
                }
                R_S[f + e] = score;
            }
            max_part[j % 4] = fmaxf(max_part[j % 4], fmaxf(R_S[f], R_S[f+1]));
        }
        float new_m = fmaxf(fmaxf(max_part[0], max_part[1]), fmaxf(max_part[2], max_part[3]));
        new_m = fmaxf(new_m, __shfl_xor_sync(row_mask, new_m, 2, 4));
        new_m = fmaxf(new_m, __shfl_xor_sync(row_mask, new_m, 1, 4));
        // 变长、local mask 或 split 可能出现整行都被 mask 的 tile。
        const bool any = !Mask || isfinite(new_m);
        rescale[row] = any ? exp2_approx(m[row] - new_m) : 1.f;
        float sum_part[4] = {};
#pragma unroll
        for (int j = 0; j < Bc / 8; ++j) {
            const int f = j * 4 + row * 2;
            R_S[f] = any ? exp2_approx(R_S[f] - (new_m - p_offset)) : 0.f;
            R_S[f+1] = any ? exp2_approx(R_S[f+1] - (new_m - p_offset)) : 0.f;
            sum_part[j % 4] += R_S[f] + R_S[f+1];
        }
        float sum = (sum_part[0] + sum_part[1]) + (sum_part[2] + sum_part[3]);
        sum += __shfl_xor_sync(row_mask, sum, 2, 4);
        sum += __shfl_xor_sync(row_mask, sum, 1, 4);
        l[row] = l[row] * rescale[row] + sum;
        m[row] = new_m;
    }
}

__device__ __forceinline__ void rescale_o(float (&R_O)[64], const float (&rescale)[2]) {
#pragma unroll
    for (int j = 0; j < D / 8; ++j) {
        R_O[j * 4] *= rescale[0];
        R_O[j * 4 + 1] *= rescale[0];
        R_O[j * 4 + 2] *= rescale[1];
        R_O[j * 4 + 3] *= rescale[1];
    }
}

}  // namespace fa3_ws
