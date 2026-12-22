#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>

#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t err = (call);                                                             \
        if (err != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                          \
        }                                                                                     \
    } while (0)

using namespace cute;
constexpr int Br = 64, Bc = 16, kHeadDim = 16, kNk = 48, kHeads = 2, kNumThreads = 128;

// 对应手写 FA3 WGMMA 的 K-major shared 布局.
// 每条 m64n16k16 由一个 128-thread warpgroup 执行, C fragment 每线程有 8 个元素.
using SmemAtom = GMMA::Layout_K_INTER_Atom<half_t>;
using Mma = MMA_Atom<SM90::GMMA::MMA_64x16x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>>;

__global__ void fa3_cute_attention_kernel(const half_t* Q, const half_t* K, const half_t* V, float* O) {
    constexpr auto q_layout = tile_to_shape(SmemAtom{}, make_shape(_64{}, _16{}));
    constexpr auto kv_layout = tile_to_shape(SmemAtom{}, make_shape(_16{}, _16{}));
    __shared__ __align__(128) half_t Q_smem[cosize(q_layout)], P_smem[cosize(q_layout)];
    __shared__ __align__(128) half_t K_smem[cosize(kv_layout)], V_smem[cosize(kv_layout)];
    auto sQ = make_tensor(make_smem_ptr(Q_smem), q_layout);
    auto sK = make_tensor(make_smem_ptr(K_smem), kv_layout);
    auto sP = make_tensor(make_smem_ptr(P_smem), q_layout);
    auto sV = make_tensor(make_smem_ptr(V_smem), kv_layout);

    const int tid = threadIdx.x, head_id = blockIdx.x;
    {
        constexpr int elems = Br * kHeadDim / kNumThreads;
        const int ld_gmem_q_r = tid * elems / kHeadDim;
        const int ld_gmem_q_c = tid * elems % kHeadDim;
        const int st_smem_q_r = tid * elems / kHeadDim;
        const int st_smem_q_c = tid * elems % kHeadDim;
        const half_t* ld_gmem_q = Q + (head_id * Br + ld_gmem_q_r) * kHeadDim + ld_gmem_q_c;
#pragma unroll
        for (int i = 0; i < elems; ++i) sQ(st_smem_q_r, st_smem_q_c + i) = ld_gmem_q[i];
    }

    auto tiled_mma = make_tiled_mma(Mma{});
    auto thr_mma = tiled_mma.get_slice(tid);
    // 用 identity tensor 查询真实逻辑坐标, 不手写片段寄存器顺序.
    auto coordinates = thr_mma.partition_C(make_identity_tensor(make_shape(_64{}, _16{})));
    auto R_O = thr_mma.partition_fragment_C(make_tensor<float>(make_shape(_64{}, _16{})));
    clear(R_O);
    auto R_Q = thr_mma.make_fragment_A(thr_mma.partition_A(sQ));
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};

    for (int tile = 0; tile < kNk / Bc; ++tile) {
        {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_k_r = tile * Bc + tid * elems / kHeadDim;
            const int ld_gmem_k_c = tid * elems % kHeadDim;
            const int st_smem_k_r = tid * elems / kHeadDim;
            const int st_smem_k_c = tid * elems % kHeadDim;
            const half_t* ld_gmem_k = K + (head_id * kNk + ld_gmem_k_r) * kHeadDim + ld_gmem_k_c;
#pragma unroll
            for (int i = 0; i < elems; ++i) sK(st_smem_k_r, st_smem_k_c + i) = ld_gmem_k[i];
        }
        {
            constexpr int elems = Bc * kHeadDim / kNumThreads;
            const int ld_gmem_v_r = tile * Bc + tid * elems / kHeadDim;
            const int ld_gmem_v_c = tid * elems % kHeadDim;
            const int st_smem_v_r = tid * elems / kHeadDim;
            const int st_smem_v_c = tid * elems % kHeadDim;
            const half_t* ld_gmem_v = V + (head_id * kNk + ld_gmem_v_r) * kHeadDim + ld_gmem_v_c;
#pragma unroll
            for (int i = 0; i < elems; ++i) sV(st_smem_v_c + i, st_smem_v_r) = ld_gmem_v[i];
        }
        cutlass::arch::fence_view_async_shared();
        __syncthreads();

        {
            auto R_K = thr_mma.make_fragment_B(thr_mma.partition_B(sK));
            auto R_S = thr_mma.partition_fragment_C(make_tensor<float>(make_shape(_64{}, _16{})));
            clear(R_S);
            warpgroup_fence_operand(R_S);
            warpgroup_arrive();
            gemm(tiled_mma, R_Q, R_K, R_S);
            warpgroup_commit_batch();
            warpgroup_wait<0>();
            warpgroup_fence_operand(R_S);

            float m_new[2] = {m[0], m[1]}, sum[2] = {};
#pragma unroll
            for (int i = 0; i < size(R_S); ++i) {
                const int row = (int(get<0>(coordinates(i))) % 16) / 8;
                R_S(i) *= 0.25f;
                m_new[row] = fmaxf(m_new[row], R_S(i));
            }
#pragma unroll
            for (int row = 0; row < 2; ++row)
                for (int mask = 2; mask >= 1; mask /= 2) m_new[row] = fmaxf(m_new[row], __shfl_xor_sync(0xffffffff, m_new[row], mask, 4));
            float scale[2] = {expf(m[0] - m_new[0]), expf(m[1] - m_new[1])};
#pragma unroll
            for (int i = 0; i < size(R_S); ++i) {
                const int st_smem_p_r = get<0>(coordinates(i));
                const int st_smem_p_c = get<1>(coordinates(i));
                const int row = (st_smem_p_r % 16) / 8;
                const float p = expf(R_S(i) - m_new[row]);
                sP(st_smem_p_r, st_smem_p_c) = half_t(p);
                sum[row] += p;
                R_O(i) *= scale[row];
            }
#pragma unroll
            for (int row = 0; row < 2; ++row) {
                for (int mask = 2; mask >= 1; mask /= 2) sum[row] += __shfl_xor_sync(0xffffffff, sum[row], mask, 4);
                l[row] = l[row] * scale[row] + sum[row];
                m[row] = m_new[row];
            }
        }
        cutlass::arch::fence_view_async_shared();
        __syncthreads();

        auto R_P = thr_mma.make_fragment_A(thr_mma.partition_A(sP));
        auto R_V = thr_mma.make_fragment_B(thr_mma.partition_B(sV));
        warpgroup_fence_operand(R_O);
        warpgroup_arrive();
        gemm(tiled_mma, R_P, R_V, R_O);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(R_O);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < size(R_O); ++i) {
        const int st_gmem_o_r = get<0>(coordinates(i));
        const int st_gmem_o_c = get<1>(coordinates(i));
        const int row = (st_gmem_o_r % 16) / 8;
        O[(head_id * Br + st_gmem_o_r) * kHeadDim + st_gmem_o_c] = R_O(i) / l[row];
    }
}

__managed__ half_t Q[kHeads][Br][kHeadDim], K[kHeads][kNk][kHeadDim], V[kHeads][kNk][kHeadDim];
__managed__ float O[kHeads][Br][kHeadDim];

int main() {
    for (int h = 0; h < kHeads; ++h) {
        for (int r = 0; r < Br; ++r)
            for (int d = 0; d < kHeadDim; ++d) Q[h][r][d] = half_t(float((h * 5 + r * 3 + d * 7) % 13 - 6) / 4);
        for (int r = 0; r < kNk; ++r)
            for (int d = 0; d < kHeadDim; ++d) {
                K[h][r][d] = half_t(float((h * 3 + r * 5 + d * 3) % 17 - 8) / 5);
                V[h][r][d] = half_t(float((h * 7 + r * 2 + d) % 19 - 9) / 6);
            }
    }
    fa3_cute_attention_kernel<<<kHeads, kNumThreads>>>(&Q[0][0][0], &K[0][0][0], &V[0][0][0], &O[0][0][0]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int h = 0; h < kHeads; ++h) {
        for (int r = 0; r < Br; ++r) {
            double weights[kNk]{}, sum = 0;
            for (int n = 0; n < kNk; ++n) {
                double score = 0;
                for (int d = 0; d < kHeadDim; ++d) score += double(float(Q[h][r][d])) * float(K[h][n][d]);
                weights[n] = std::exp(score / 4);
                sum += weights[n];
            }
            for (int d = 0; d < kHeadDim; ++d) {
                double expected = 0;
                for (int n = 0; n < kNk; ++n) expected += weights[n] / sum * float(V[h][n][d]);
                assert(std::abs(O[h][r][d] - expected) < 0.002);
            }
        }
    }
}
