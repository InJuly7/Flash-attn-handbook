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

constexpr int kRows = 2, kCols = 8;

// 每个线程处理一行. 输入分数含 1000 左右的大数, 观察减最大值的位置.
__global__ void stable_softmax_kernel(const float* S, float* P) {
    constexpr int elems = kCols;
    const int tid = threadIdx.x;
    const int ld_gmem_s_r = tid * elems / kCols;
    const int ld_gmem_s_c = tid * elems % kCols;
    const float* ld_gmem_s = S + ld_gmem_s_r * kCols + ld_gmem_s_c;
    float m = -INFINITY;
    for (int i = 0; i < elems; ++i) m = fmaxf(m, ld_gmem_s[i]);
    float l = 0;
    for (int i = 0; i < elems; ++i) l += expf(ld_gmem_s[i] - m);
    const int st_gmem_p_r = tid * elems / kCols;
    const int st_gmem_p_c = tid * elems % kCols;
    float* st_gmem_p = P + st_gmem_p_r * kCols + st_gmem_p_c;
    for (int i = 0; i < elems; ++i) st_gmem_p[i] = expf(ld_gmem_s[i] - m) / l;
}

__managed__ float S[kRows][kCols], P[kRows][kCols];

int main() {
    for (int c = 0; c < kCols; ++c) {
        S[0][c] = float(c - 4);
        S[1][c] = S[0][c] + 1000;
    }
    stable_softmax_kernel<<<1, kRows>>>(&S[0][0], &P[0][0]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double sum = 0;
    for (int c = 0; c < kCols; ++c) sum += std::exp(double(S[0][c]));
    for (int r = 0; r < kRows; ++r) {
        double actual_sum = 0;
        for (int c = 0; c < kCols; ++c) {
            assert(std::abs(P[r][c] - std::exp(double(S[0][c])) / sum) < 1e-6);
            actual_sum += P[r][c];
        }
        assert(std::abs(actual_sum - 1) < 1e-6);
    }
}
