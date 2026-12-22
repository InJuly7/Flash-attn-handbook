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

constexpr int kBatch = 2, kHeads = 2, kNq = 5, kNk = 9, kD = 4;
constexpr int kThreads = 32;

// Q/K/V/O: [B,H,N,D]. S/P: [B,H,Nq,Nk].
// 每个线程计算一个分数, QK 结果写入 GMem.
__global__ void qk_kernel(const float* Q, const float* K, float* S) {
    const int head_id = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int elems = 1;
    if (tid * elems >= kNq * kNk) return;
    const int st_gmem_s_r = tid * elems / kNk;
    const int st_gmem_s_c = tid * elems % kNk;
    float score = 0;
    for (int d = 0; d < kD; ++d) {
        const int ld_gmem_q_r = st_gmem_s_r, ld_gmem_q_c = d;
        const int ld_gmem_k_r = st_gmem_s_c, ld_gmem_k_c = d;
        score += Q[(head_id * kNq + ld_gmem_q_r) * kD + ld_gmem_q_c] * K[(head_id * kNk + ld_gmem_k_r) * kD + ld_gmem_k_c];
    }
    S[(head_id * kNq + st_gmem_s_r) * kNk + st_gmem_s_c] = score * rsqrtf(float(kD));
}

// 每个线程负责一行, 读取 S 并将归一化后的 P 写回 GMem.
__global__ void softmax_kernel(const float* S, float* P) {
    const int head_id = blockIdx.y;
    const int ld_gmem_s_r = threadIdx.x;
    if (ld_gmem_s_r >= kNq) return;
    const float* ld_gmem_s = S + (head_id * kNq + ld_gmem_s_r) * kNk;
    float m = -INFINITY;
    for (int ld_gmem_s_c = 0; ld_gmem_s_c < kNk; ++ld_gmem_s_c) m = fmaxf(m, ld_gmem_s[ld_gmem_s_c]);
    float l = 0;
    for (int ld_gmem_s_c = 0; ld_gmem_s_c < kNk; ++ld_gmem_s_c) l += expf(ld_gmem_s[ld_gmem_s_c] - m);
    const int st_gmem_p_r = ld_gmem_s_r;
    float* st_gmem_p = P + (head_id * kNq + st_gmem_p_r) * kNk;
    for (int st_gmem_p_c = 0; st_gmem_p_c < kNk; ++st_gmem_p_c) {
        const int ld_gmem_s_c = st_gmem_p_c;
        st_gmem_p[st_gmem_p_c] = expf(ld_gmem_s[ld_gmem_s_c] - m) / l;
    }
}

// 每个线程计算一个 O 元素.
__global__ void pv_kernel(const float* P, const float* V, float* O) {
    const int head_id = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int elems = 1;
    if (tid * elems >= kNq * kD) return;
    const int st_gmem_o_r = tid * elems / kD;
    const int st_gmem_o_c = tid * elems % kD;
    float out = 0;
    for (int n = 0; n < kNk; ++n) {
        const int ld_gmem_p_r = st_gmem_o_r, ld_gmem_p_c = n;
        const int ld_gmem_v_r = n, ld_gmem_v_c = st_gmem_o_c;
        out += P[(head_id * kNq + ld_gmem_p_r) * kNk + ld_gmem_p_c] * V[(head_id * kNk + ld_gmem_v_r) * kD + ld_gmem_v_c];
    }
    O[(head_id * kNq + st_gmem_o_r) * kD + st_gmem_o_c] = out;
}

// 固定小输入仅供独立测试使用.
__managed__ float Q[kBatch * kHeads * kNq * kD], K[kBatch * kHeads * kNk * kD], V[kBatch * kHeads * kNk * kD];
__managed__ float S[kBatch * kHeads * kNq * kNk], P[kBatch * kHeads * kNq * kNk], O[kBatch * kHeads * kNq * kD];

int main() {
    for (int i = 0; i < kBatch * kHeads * kNq * kD; ++i) Q[i] = float(i % 11 - 5) / 3;
    for (int i = 0; i < kBatch * kHeads * kNk * kD; ++i) {
        K[i] = float(i % 13 - 6) / 4;
        V[i] = float(i % 17 - 8) / 5;
    }
    qk_kernel<<<dim3((kNq * kNk + kThreads - 1) / kThreads, kBatch * kHeads), kThreads>>>(Q, K, S);
    CUDA_CHECK(cudaGetLastError());
    softmax_kernel<<<dim3(1, kBatch * kHeads), kThreads>>>(S, P);
    CUDA_CHECK(cudaGetLastError());
    pv_kernel<<<dim3((kNq * kD + kThreads - 1) / kThreads, kBatch * kHeads), kThreads>>>(P, V, O);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // CPU double 参考, 独立计算每行的分数与加权结果.
    for (int bh = 0; bh < kBatch * kHeads; ++bh) {
        for (int r = 0; r < kNq; ++r) {
            double weights[kNk], sum = 0;
            for (int n = 0; n < kNk; ++n) {
                double score = 0;
                for (int d = 0; d < kD; ++d) score += double(Q[(bh * kNq + r) * kD + d]) * K[(bh * kNk + n) * kD + d];
                weights[n] = std::exp(score / std::sqrt(double(kD)));
                sum += weights[n];
            }
            for (int d = 0; d < kD; ++d) {
                double expected = 0;
                for (int n = 0; n < kNk; ++n) expected += weights[n] / sum * V[(bh * kNk + n) * kD + d];
                assert(std::abs(O[(bh * kNq + r) * kD + d] - expected) < 1e-5);
            }
        }
    }
}
