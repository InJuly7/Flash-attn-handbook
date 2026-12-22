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

constexpr int kRows = 2, kCols = 9, kTile = 4;

// 每个线程负责一行, 逐块更新 m/l, 第二遍读取分数得到完整 P.
__global__ void online_softmax_kernel(const float* S, float* P) {
    constexpr int elems = kCols;
    const int tid = threadIdx.x;
    const int ld_gmem_s_r = tid * elems / kCols;
    const float* row = S + ld_gmem_s_r * kCols;
    float m = -INFINITY, l = 0;
    for (int tile = 0; tile < (kCols + kTile - 1) / kTile; ++tile) {
        const int ld_gmem_s_c = tile * kTile;
        const float* ld_gmem_s = row + ld_gmem_s_c;
        const int valid = min(kTile, kCols - ld_gmem_s_c);
        float m_new = m;
        for (int i = 0; i < valid; ++i) m_new = fmaxf(m_new, ld_gmem_s[i]);
        l *= expf(m - m_new);
        for (int i = 0; i < valid; ++i) l += expf(ld_gmem_s[i] - m_new);
        m = m_new;
    }
    const int st_gmem_p_r = tid * elems / kCols;
    const int st_gmem_p_c = 0;
    float* st_gmem_p = P + st_gmem_p_r * kCols + st_gmem_p_c;
    for (int ld_gmem_s_c = 0; ld_gmem_s_c < elems; ++ld_gmem_s_c) {
        st_gmem_p[ld_gmem_s_c] = expf(row[ld_gmem_s_c] - m) / l;
    }
}

__managed__ float S[kRows][kCols], P[kRows][kCols];

int main() {
    const float scores[kCols] = {-5, 0, -4, -1, 2, 4, 1, 3, 5};
    for (int c = 0; c < kCols; ++c) {
        S[0][c] = scores[c];
        S[1][c] = scores[kCols - 1 - c] + 1000;
    }
    online_softmax_kernel<<<1, kRows>>>(&S[0][0], &P[0][0]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double sum = 0;
    for (float s : scores) sum += std::exp(double(s));
    for (int c = 0; c < kCols; ++c) {
        assert(std::abs(P[0][c] - std::exp(double(scores[c])) / sum) < 1e-6);
        assert(std::abs(P[1][c] - std::exp(double(scores[kCols - 1 - c])) / sum) < 1e-6);
    }
}
