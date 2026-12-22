#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t err = (call);                                                             \
        if (err != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                          \
        }                                                                                     \
    } while (0)

constexpr int kRows = 2, kNk = 9, kD = 4, kTile = 4;

// 每个线程负责一个 Q 行, 保留 m/l 和整个 O 行的分子.
// S 已给出, 这里只关注 Online Softmax 与 PV 累计的融合.
__global__ void online_softmax_weighted_sum_kernel(const float* S, const float* V, float* O) {
    const int ld_gmem_s_r = threadIdx.x;
    float m = -INFINITY, l = 0, R_O[kD]{};
    for (int tile = 0; tile < (kNk + kTile - 1) / kTile; ++tile) {
        const int ld_gmem_s_c = tile * kTile;
        const float* ld_gmem_s = S + ld_gmem_s_r * kNk + ld_gmem_s_c;
        const int valid = min(kTile, kNk - ld_gmem_s_c);
        float m_new = m;
        for (int i = 0; i < valid; ++i) m_new = fmaxf(m_new, ld_gmem_s[i]);
        const float scale = expf(m - m_new);
        l *= scale;
        for (int d = 0; d < kD; ++d) R_O[d] *= scale;
        for (int i = 0; i < valid; ++i) {
            const float p = expf(ld_gmem_s[i] - m_new);
            l += p;
            const int ld_gmem_v_r = tile * kTile + i;
            for (int ld_gmem_v_c = 0; ld_gmem_v_c < kD; ++ld_gmem_v_c) {
                R_O[ld_gmem_v_c] += p * V[ld_gmem_v_r * kD + ld_gmem_v_c];
            }
        }
        m = m_new;
    }
    constexpr int elems = kD;
    const int st_gmem_o_r = threadIdx.x * elems / kD;
    const int st_gmem_o_c = threadIdx.x * elems % kD;
    float* st_gmem_o = O + st_gmem_o_r * kD + st_gmem_o_c;
    for (int i = 0; i < elems; ++i) st_gmem_o[i] = R_O[i] / l;
}

__managed__ float S[kRows][kNk], V[kNk][kD], O[kRows][kD];

int main() {
    for (int n = 0; n < kNk; ++n) {
        S[0][n] = float(n - 4);
        S[1][n] = float(4 - n);
        for (int d = 0; d < kD; ++d) V[n][d] = float((n * (d + 1)) % 11 - 5);
    }
    online_softmax_weighted_sum_kernel<<<1, kRows>>>(&S[0][0], &V[0][0], &O[0][0]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int r = 0; r < kRows; ++r) {
        double l = 0;
        for (int n = 0; n < kNk; ++n) l += std::exp(double(S[r][n]));
        for (int d = 0; d < kD; ++d) {
            double expected = 0;
            for (int n = 0; n < kNk; ++n) expected += std::exp(double(S[r][n])) / l * V[n][d];
            assert(std::abs(O[r][d] - expected) < 1e-5);
        }
    }
}
