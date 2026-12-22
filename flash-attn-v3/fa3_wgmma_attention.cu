#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdint>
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

// shared generic proxy 写入后, 发布给 WGMMA 的 async proxy.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define WGMMA_FENCE_REGS(c) asm volatile("" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]))
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WGMMA_M64N8K16_F32_SS(c, desc_a, desc_b)             \
    asm volatile(                                            \
        "{ .reg .pred p; setp.ne.u32 p, 1, 0;"               \
        " wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16" \
        " {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"           \
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])     \
        : "l"(desc_a), "l"(desc_b)                           \
        : "memory")
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(n) : "memory")

constexpr int Br = 64, Bc = 16, kHeadDim = 16, kNk = 48;
constexpr int kHeads = 2, kNumThreads = 128, kWarpSize = 32;

// WGMMA SS 无 swizzle 的 K-major 物理布局.
// 每个 8 x 16 tile: [K 分片:2][非 K 维:8][K:8], 共 256 B.
__device__ __forceinline__ int kmajor_offset(int r, int c) { return (r / 8) * 128 + (c / 8) * 64 + (r % 8) * 8 + c % 8; }

__device__ __forceinline__ uint64_t smem_descriptor(const half* ptr) {
    const uint64_t address = __cvta_generic_to_shared(ptr);
    // start / leading / stride 的单位为 16 B. leading=128 B, stride=256 B.
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}

// 1 CTA / 1 warpgroup 处理一个 head 的 64 个 Q 行.
// 每轮用两条 WGMMA 计算 S[64,16], 执行 online softmax, 再用两条 WGMMA 累计 O[64,16].
// 这里先使用同步的 GMem → SMem 搬运, 将 WGMMA 和 online-softmax 数据流独立跑通.
__global__ void fa3_wgmma_attention_kernel(const half* Q, const half* K, const half* V, float* O) {
    const int tid = threadIdx.x, head_id = blockIdx.x;
    const int warp_id = tid / kWarpSize, lane_id = tid % kWarpSize;

    __shared__ __align__(128) half Q_smem[Br * kHeadDim], K_smem[Bc * kHeadDim];
    __shared__ __align__(128) half P_smem[Br * Bc], V_smem[kHeadDim * Bc];

    {
        constexpr int elems = Br * kHeadDim / kNumThreads;
        const int ld_gmem_q_r = tid * elems / kHeadDim;
        const int ld_gmem_q_c = tid * elems % kHeadDim;
        const int st_smem_q_r = tid * elems / kHeadDim;
        const int st_smem_q_c = tid * elems % kHeadDim;
        const half* ld_gmem_q = Q + (head_id * Br + ld_gmem_q_r) * kHeadDim + ld_gmem_q_c;
#pragma unroll
        for (int i = 0; i < elems; ++i) Q_smem[kmajor_offset(st_smem_q_r, st_smem_q_c + i)] = ld_gmem_q[i];
    }
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();

    // m64n8k16 的 4 个 FP32 寄存器在每个 warp 内:
    // r=16*warp_id+lane_id/4, c=2*(lane_id%4).
    // f0/f1: (r,c/c+1); f2/f3: (r+8,c/c+1).
    // j=0/1 分别对应输出第 0~7/8~15 列; 每线程共 8 个输出元素.
    const int r = 16 * warp_id + lane_id / 4;
    const int c = 2 * (lane_id % 4);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    float R_O[2][4] = {};

    for (int tile = 0; tile < kNk / Bc; ++tile) {
        {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_k_r = tile * Bc + tid * elems / kHeadDim;
            const int ld_gmem_k_c = tid * elems % kHeadDim;
            const int st_smem_k_r = tid * elems / kHeadDim;
            const int st_smem_k_c = tid * elems % kHeadDim;
            const half* ld_gmem_k = K + (head_id * kNk + ld_gmem_k_r) * kHeadDim + ld_gmem_k_c;
#pragma unroll
            for (int i = 0; i < elems; ++i) K_smem[kmajor_offset(st_smem_k_r, st_smem_k_c + i)] = ld_gmem_k[i];
        }
        {
            // PV 中 V 的 K 维是序列维, 因此物理上按 V^T 的 K-major 分组.
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_v_r = tile * Bc + tid * elems / kHeadDim;
            const int ld_gmem_v_c = tid * elems % kHeadDim;
            const int st_smem_v_r = tid * elems / kHeadDim;
            const int st_smem_v_c = tid * elems % kHeadDim;
            const half* ld_gmem_v = V + (head_id * kNk + ld_gmem_v_r) * kHeadDim + ld_gmem_v_c;
#pragma unroll
            for (int i = 0; i < elems; ++i) V_smem[kmajor_offset(st_smem_v_c + i, st_smem_v_r)] = ld_gmem_v[i];
        }
        FENCE_PROXY_ASYNC_SHARED();
        __syncthreads();

        {
            float R_S[2][4] = {};
            const uint64_t desc_q = smem_descriptor(Q_smem);
            WGMMA_FENCE_REGS(R_S[0]);
            WGMMA_FENCE_REGS(R_S[1]);
            WGMMA_FENCE();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ld_smem_k_r = j * 8, ld_smem_k_c = 0;
                const uint64_t desc_k = smem_descriptor(K_smem + kmajor_offset(ld_smem_k_r, ld_smem_k_c));
                WGMMA_M64N8K16_F32_SS(R_S[j], desc_q, desc_k);
            }
            WGMMA_COMMIT_GROUP();
            WGMMA_WAIT_GROUP(0);
            WGMMA_FENCE_REGS(R_S[0]);
            WGMMA_FENCE_REGS(R_S[1]);

#pragma unroll
            for (int row = 0; row < 2; ++row) {
                const int f = row * 2;
                float m_new = m[row];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    R_S[j][f] *= 0.25f;
                    R_S[j][f + 1] *= 0.25f;
                    m_new = fmaxf(m_new, fmaxf(R_S[j][f], R_S[j][f + 1]));
                }
                // 同一 Q 行的 16 个分数散布在 4 个 lane, 每 lane 持 4 个.
                for (int mask = 2; mask >= 1; mask /= 2) m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, mask, 4));
                const float scale = expf(m[row] - m_new);
                float sum = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    R_O[j][f] *= scale;
                    R_O[j][f + 1] *= scale;
                    const float p0 = expf(R_S[j][f] - m_new), p1 = expf(R_S[j][f + 1] - m_new);
                    sum += p0 + p1;
                    const int st_smem_p_r = r + row * 8;
                    const int st_smem_p_c = j * 8 + c;
                    P_smem[kmajor_offset(st_smem_p_r, st_smem_p_c)] = __float2half(p0);
                    P_smem[kmajor_offset(st_smem_p_r, st_smem_p_c + 1)] = __float2half(p1);
                }
                for (int mask = 2; mask >= 1; mask /= 2) sum += __shfl_xor_sync(0xffffffff, sum, mask, 4);
                l[row] = l[row] * scale + sum;
                m[row] = m_new;
            }
        }
        FENCE_PROXY_ASYNC_SHARED();
        __syncthreads();

        const uint64_t desc_p = smem_descriptor(P_smem);
        WGMMA_FENCE_REGS(R_O[0]);
        WGMMA_FENCE_REGS(R_O[1]);
        WGMMA_FENCE();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ld_smem_v_r = 0, ld_smem_v_c = j * 8;
            const uint64_t desc_v = smem_descriptor(V_smem + kmajor_offset(ld_smem_v_c, ld_smem_v_r));
            WGMMA_M64N8K16_F32_SS(R_O[j], desc_p, desc_v);
        }
        WGMMA_COMMIT_GROUP();
        WGMMA_WAIT_GROUP(0);
        WGMMA_FENCE_REGS(R_O[0]);
        WGMMA_FENCE_REGS(R_O[1]);
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            // 每个线程写回 2 行 x 2 列 x 2 片段, 共 8 个 FP32.
            const int st_gmem_o_r = r + row * 8;
            const int st_gmem_o_c = j * 8 + c;
            float* st_gmem_o = O + (head_id * Br + st_gmem_o_r) * kHeadDim + st_gmem_o_c;
            st_gmem_o[0] = R_O[j][2 * row] / l[row];
            st_gmem_o[1] = R_O[j][2 * row + 1] / l[row];
        }
    }
}

__managed__ half Q[kHeads][Br][kHeadDim], K[kHeads][kNk][kHeadDim], V[kHeads][kNk][kHeadDim];
__managed__ float O[kHeads][Br][kHeadDim];

int main() {
    for (int h = 0; h < kHeads; ++h) {
        for (int r = 0; r < Br; ++r)
            for (int d = 0; d < kHeadDim; ++d) Q[h][r][d] = __float2half(float((h * 5 + r * 3 + d * 7) % 13 - 6) / 4);
        for (int r = 0; r < kNk; ++r)
            for (int d = 0; d < kHeadDim; ++d) {
                K[h][r][d] = __float2half(float((h * 3 + r * 5 + d * 3) % 17 - 8) / 5);
                V[h][r][d] = __float2half(float((h * 7 + r * 2 + d) % 19 - 9) / 6);
            }
    }
    fa3_wgmma_attention_kernel<<<kHeads, kNumThreads>>>(&Q[0][0][0], &K[0][0][0], &V[0][0][0], &O[0][0][0]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int h = 0; h < kHeads; ++h) {
        for (int r = 0; r < Br; ++r) {
            double weights[kNk]{}, sum = 0;
            for (int n = 0; n < kNk; ++n) {
                double score = 0;
                for (int d = 0; d < kHeadDim; ++d) score += double(__half2float(Q[h][r][d])) * __half2float(K[h][n][d]);
                weights[n] = std::exp(score / 4);
                sum += weights[n];
            }
            for (int d = 0; d < kHeadDim; ++d) {
                double expected = 0;
                for (int n = 0; n < kNk; ++n) expected += weights[n] / sum * __half2float(V[h][n][d]);
                // WGMMA 的 P 操作数转换为 FP16, CPU 使用 double 概率.
                assert(std::abs(O[h][r][d] - expected) < 0.002);
            }
        }
    }
}
