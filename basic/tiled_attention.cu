#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t err = (call);                                                             \
        if (err != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                          \
        }                                                                                     \
    } while (0)

constexpr int kBatch = 2, kHeads = 2, kNq = 19, kNk = 21, kD = 8;
constexpr int Br = 16, Bc = 8, kNumThreads = Br;

// 每个 CTA 处理 Br 个 Q 行, 沿 K/V 序列逐块迭代.
// 每个线程独立计算一个 Q 行的 S、P 和 O, 不在 GMem 保存 S/P.
__global__ void tiled_attention_kernel(const float* Q, const float* K, const float* V, float* O, bool causal) {
    const int tid = threadIdx.x;
    const int Q_tile_id = blockIdx.x, head_id = blockIdx.y;
    __shared__ float Q_smem[Br][kD], K_smem[Bc][kD], V_smem[Bc][kD];

    {
        constexpr int elems = Br * kD / kNumThreads;
        const int ld_gmem_q_r = Q_tile_id * Br + tid * elems / kD;
        const int ld_gmem_q_c = tid * elems % kD;
        const int st_smem_q_r = tid * elems / kD;
        const int st_smem_q_c = tid * elems % kD;
        for (int i = 0; i < elems; ++i) {
            Q_smem[st_smem_q_r][st_smem_q_c + i] = ld_gmem_q_r < kNq ? Q[(head_id * kNq + ld_gmem_q_r) * kD + ld_gmem_q_c + i] : 0;
        }
    }
    __syncthreads();

    const int q_r = Q_tile_id * Br + tid;
    float m = -INFINITY, l = 0, R_O[kD]{};
    for (int tile = 0; tile < (kNk + Bc - 1) / Bc; ++tile) {
        {
            constexpr int elems = Bc * kD / kNumThreads;
            const int ld_gmem_k_r = tile * Bc + tid * elems / kD;
            const int ld_gmem_k_c = tid * elems % kD;
            const int st_smem_k_r = tid * elems / kD;
            const int st_smem_k_c = tid * elems % kD;
            for (int i = 0; i < elems; ++i) {
                K_smem[st_smem_k_r][st_smem_k_c + i] = ld_gmem_k_r < kNk ? K[(head_id * kNk + ld_gmem_k_r) * kD + ld_gmem_k_c + i] : 0;
            }
        }
        {
            constexpr int elems = Bc * kD / kNumThreads;
            const int ld_gmem_v_r = tile * Bc + tid * elems / kD;
            const int ld_gmem_v_c = tid * elems % kD;
            const int st_smem_v_r = tid * elems / kD;
            const int st_smem_v_c = tid * elems % kD;
            for (int i = 0; i < elems; ++i) {
                V_smem[st_smem_v_r][st_smem_v_c + i] = ld_gmem_v_r < kNk ? V[(head_id * kNk + ld_gmem_v_r) * kD + ld_gmem_v_c + i] : 0;
            }
        }
        __syncthreads();

        // Q 尾块的无效线程仍参加全部 CTA 同步和协作搬运.
        if (q_r < kNq) {
            float R_S[Bc], m_new = m;
            for (int n = 0; n < Bc; ++n) {
                const int k_r = tile * Bc + n;
                // causal 对齐到 KV 序列末尾, 允许 Nq != Nk.
                bool valid = k_r < kNk && (!causal || k_r <= q_r + kNk - kNq);
                float score = 0;
                if (valid) {
                    const int ld_smem_q_r = tid, ld_smem_k_r = n;
                    for (int d = 0; d < kD; ++d) {
                        const int ld_smem_q_c = d, ld_smem_k_c = d;
                        score += Q_smem[ld_smem_q_r][ld_smem_q_c] * K_smem[ld_smem_k_r][ld_smem_k_c];
                    }
                }
                R_S[n] = valid ? score * rsqrtf(float(kD)) : -INFINITY;
                m_new = fmaxf(m_new, R_S[n]);
            }
            const float scale = expf(m - m_new);
            l *= scale;
            for (int d = 0; d < kD; ++d) R_O[d] *= scale;
            for (int n = 0; n < Bc; ++n) {
                const float p = expf(R_S[n] - m_new);
                l += p;
                const int ld_smem_v_r = n;
                for (int ld_smem_v_c = 0; ld_smem_v_c < kD; ++ld_smem_v_c) {
                    R_O[ld_smem_v_c] += p * V_smem[ld_smem_v_r][ld_smem_v_c];
                }
            }
            m = m_new;
        }
        __syncthreads();
    }

    if (q_r < kNq) {
        constexpr int elems = kD;
        const int st_gmem_o_r = Q_tile_id * Br + tid * elems / kD;
        const int st_gmem_o_c = tid * elems % kD;
        float* st_gmem_o = O + (head_id * kNq + st_gmem_o_r) * kD + st_gmem_o_c;
        for (int i = 0; i < elems; ++i) st_gmem_o[i] = R_O[i] / l;
    }
}

__managed__ float Q[kBatch * kHeads * kNq][kD], K[kBatch * kHeads * kNk][kD];
__managed__ float V[kBatch * kHeads * kNk][kD], O[kBatch * kHeads * kNq][kD];

int main() {
    for (int r = 0; r < kBatch * kHeads * kNq; ++r)
        for (int d = 0; d < kD; ++d) Q[r][d] = float((r * 3 + d) % 11 - 5);
    for (int r = 0; r < kBatch * kHeads * kNk; ++r)
        for (int d = 0; d < kD; ++d) {
            K[r][d] = float((r + d * 5) % 13 - 6);
            V[r][d] = float((r * 2 + d) % 17 - 8) / 5;
        }
    for (bool causal : {false, true}) {
        tiled_attention_kernel<<<dim3((kNq + Br - 1) / Br, kBatch * kHeads), kNumThreads>>>(&Q[0][0], &K[0][0], &V[0][0], &O[0][0], causal);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int bh = 0; bh < kBatch * kHeads; ++bh) {
            for (int r = 0; r < kNq; ++r) {
                double weights[kNk]{}, sum = 0;
                const int limit = causal ? r + kNk - kNq + 1 : kNk;
                for (int n = 0; n < limit; ++n) {
                    double score = 0;
                    for (int d = 0; d < kD; ++d) score += double(Q[bh * kNq + r][d]) * K[bh * kNk + n][d];
                    weights[n] = std::exp(score / std::sqrt(double(kD)));
                    sum += weights[n];
                }
                for (int d = 0; d < kD; ++d) {
                    double expected = 0;
                    for (int n = 0; n < limit; ++n) expected += weights[n] / sum * V[bh * kNk + n][d];
                    assert(std::abs(O[bh * kNq + r][d] - expected) < 1e-5);
                }
            }
        }
    }
}
