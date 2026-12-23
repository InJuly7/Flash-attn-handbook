#include "fa3_hopper_primitives.cuh"
#include <cooperative_groups.h>

#define FENCE_MBARRIER_INIT_CLUSTER() asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory")
#define TMA_MULTICAST_4D(dst, map, d, h, s, b, bar, mask) \
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster " \
                 "[%0], [%1, {%2,%3,%4,%5}], [%6], %7;" :: "r"(dst), "l"(map), "r"(d), "r"(h), \
                 "r"(s), "r"(b), "r"(bar), "h"(mask) : "memory")
#define TMA_STORE_4D(map, d, h, s, b, src) \
    asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%1,%2,%3,%4}], [%5];" \
                 :: "l"(map), "r"(d), "r"(h), "r"(s), "r"(b), "r"(src) : "memory")
#define TMA_STORE_COMMIT() asm volatile("cp.async.bulk.commit_group;" ::: "memory")
#define TMA_STORE_WAIT() asm volatile("cp.async.bulk.wait_group 0;" ::: "memory")
#define WGMMA_M64N128K16_FP16_SS_PV(c, a, b) \
    asm volatile("{.reg .pred p; setp.ne.u32 p, 1, 0;" \
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 " WGMMA_ACC_NAMES \
                 ", %64, %65, p, 1, 1, 0, 1;}" : WGMMA_ACC_ARGS(c) : "l"(a), "l"(b) : "memory")

namespace fa3_cluster {
using namespace fa3;
namespace cg = cooperative_groups;

template <bool Cluster>
__device__ __forceinline__ void sync_tile() {
    if constexpr (Cluster) cg::this_cluster().sync();
    else __syncthreads();
}

template <bool Cluster>
__device__ __forceinline__ void load_kv(__half* smem, const CUtensorMap* map,
                                        int row, int head, int batch, uint32_t bar) {
    // FP16 D=128: 两个 128 x 64 TMA box，共 32 KiB。cluster 内两个 CTA
    // 的 shared slot 地址一致，rank0 的 TMA multicast 同时完成两个 full barrier。
    constexpr int cols = 64;
#pragma unroll
    for (int col = 0; col < D; col += cols) {
        const int ld_gmem_r = row, ld_gmem_c = col;
        const int st_smem_r = 0, st_smem_c = col;
        const uint32_t st_smem = shared_address(smem + st_smem_r * cols + st_smem_c / cols * Bc * cols);
        if constexpr (Cluster) {
            constexpr uint16_t mask = 0x3;
            TMA_MULTICAST_4D(st_smem, map, ld_gmem_c, head, ld_gmem_r, batch, bar, mask);
        } else {
            TMA_LOAD_4D(st_smem, map, ld_gmem_c, head, ld_gmem_r, batch, bar);
        }
    }
}

template <bool Cluster, bool RegisterP>
__global__ void fa3_cluster_kernel(const __grid_constant__ CUtensorMap q_map,
                                   const __grid_constant__ CUtensorMap k_map,
                                   const __grid_constant__ CUtensorMap v_map,
                                   const __grid_constant__ CUtensorMap o_map,
                                   float* LSE, int heads, int sq, int sk) {
    const int tid = threadIdx.x, warp_id = tid / 32, lane_id = tid % 32;
    const int r = warp_id * 16 + lane_id / 4, c = (lane_id % 4) * 2;
    const int q_tile = blockIdx.x, b = blockIdx.y / heads, h = blockIdx.y % heads;
    const int rank = Cluster ? int(cg::this_cluster().block_rank()) : 0;
    extern __shared__ __align__(1024) unsigned char shared[];
    __half* Q_smem = reinterpret_cast<__half*>(shared);
    __half* K_smem = Q_smem + Br * D;
    __half* V_smem = K_smem + Bc * D;
    __half* P_smem = V_smem + Bc * D;
    __shared__ __align__(8) uint64_t q_full, kv_full;
    const uint32_t q_bar = shared_address(&q_full), kv_bar = shared_address(&kv_full);

    if (tid == 0) {
        MBARRIER_INIT(q_bar);
        MBARRIER_INIT(kv_bar);
        FENCE_PROXY_ASYNC_SHARED();
        if constexpr (Cluster) FENCE_MBARRIER_INIT_CLUSTER();
        MBARRIER_EXPECT_TX(q_bar, int(Br * D * sizeof(__half)));
        load_tile<__half, Br>(Q_smem, &q_map, q_tile * Br, h, b, q_bar);
    }
    sync_tile<Cluster>();
    MBARRIER_WAIT(q_bar, 0);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    float R_O[64] = {};
    constexpr float scale = kLog2E / 11.313708498984761f;

    for (int tile = 0; tile < sk / Bc; ++tile) {
        if (tid == 0) MBARRIER_EXPECT_TX(kv_bar, int(2 * Bc * D * sizeof(__half)));
        // 每个 rank 都先登记自己的 transaction bytes，再由 rank0 multicast。
        sync_tile<Cluster>();
        if (tid == 0 && rank == 0) {
            load_kv<Cluster>(K_smem, &k_map, tile * Bc, h, b, kv_bar);
            load_kv<Cluster>(V_smem, &v_map, tile * Bc, h, b, kv_bar);
        }
        MBARRIER_WAIT(kv_bar, tile % 2);

        float R_S[64] = {};
        {
            WGMMA_FENCE_ACC(R_S);
            WGMMA_FENCE();
#pragma unroll
            for (int d = 0; d < D; d += 16) {
                const int ld_smem_q_c = d, ld_smem_k_c = d;
                const uint64_t desc_q = kmajor_desc<__half, Br>(Q_smem, ld_smem_q_c);
                const uint64_t desc_k = kmajor_desc<__half, Bc>(K_smem, ld_smem_k_c);
                WGMMA_M64N128K16_FP16_SS(R_S, desc_q, desc_k);
            }
            WGMMA_COMMIT();
            WGMMA_WAIT();
            WGMMA_FENCE_ACC(R_S);
        }
        {
#pragma unroll
            for (int row = 0; row < 2; ++row) {
                float max_part[4] = {m[row], m[row], m[row], m[row]};
#pragma unroll
                for (int j = 0; j < Bc / 8; ++j) {
                    const int f = j * 4 + row * 2;
                    R_S[f] *= scale;
                    R_S[f+1] *= scale;
                    max_part[j % 4] = fmaxf(max_part[j % 4], fmaxf(R_S[f], R_S[f+1]));
                }
                float m_new = fmaxf(fmaxf(max_part[0], max_part[1]), fmaxf(max_part[2], max_part[3]));
                m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 2, 4));
                m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 1, 4));
                const float rescale = exp2_approx(m[row] - m_new);
                float sum_part[4] = {};
#pragma unroll
                for (int j = 0; j < Bc / 8; ++j) {
                    const int f = j * 4 + row * 2;
                    R_S[f] = exp2_approx(R_S[f] - m_new);
                    R_S[f+1] = exp2_approx(R_S[f+1] - m_new);
                    sum_part[j % 4] += R_S[f] + R_S[f+1];
                    R_O[f] *= rescale;
                    R_O[f+1] *= rescale;
                    if constexpr (!RegisterP) {
                        const int st_smem_p_r = r + row * 8, st_smem_p_c = j * 8 + c;
                        const int physical = (st_smem_p_c / 64) * Br * 128 +
                                             swizzle128(st_smem_p_r * 128 + (st_smem_p_c % 64) * 2);
                        auto* st_smem_p = reinterpret_cast<__half2*>(reinterpret_cast<uint8_t*>(P_smem) + physical);
                        *st_smem_p = __floats2half2_rn(R_S[f], R_S[f+1]);
                    }
                }
                float sum = (sum_part[0] + sum_part[1]) + (sum_part[2] + sum_part[3]);
                sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
                l[row] = l[row] * rescale + sum;
                m[row] = m_new;
            }
        }
        {
            if constexpr (!RegisterP) {
                FENCE_PROXY_ASYNC_SHARED();
                __syncthreads();
            }
            WGMMA_FENCE_ACC(R_O);
            WGMMA_FENCE();
#pragma unroll
            for (int k = 0; k < Bc; k += 16) {
                const int ld_smem_v_r = k, ld_smem_v_c = 0;
                const uint64_t desc_v = descriptor(V_smem + ld_smem_v_r * 64 + ld_smem_v_c, Bc * 128);
                if constexpr (RegisterP) {
                    const int j = k / 8 * 4;
                    uint32_t R_P[4] = {pack_fp16(R_S[j], R_S[j+1]), pack_fp16(R_S[j+2], R_S[j+3]),
                                       pack_fp16(R_S[j+4], R_S[j+5]), pack_fp16(R_S[j+6], R_S[j+7])};
                    WGMMA_M64N128K16_FP16_RS(R_O, R_P, desc_v);
                } else {
                    const int ld_smem_p_c = k;
                    const uint64_t desc_p = kmajor_desc<__half, Br>(P_smem, ld_smem_p_c);
                    WGMMA_M64N128K16_FP16_SS_PV(R_O, desc_p, desc_v);
                }
            }
            WGMMA_COMMIT();
            WGMMA_WAIT();
            WGMMA_FENCE_ACC(R_O);
        }
        // 两个 CTA 的 PV 均完成，rank0 才能覆写这一轮的 KV slot。
        sync_tile<Cluster>();
    }

    // TMA epilogue: Q 的 shared 空间复用成 O，逻辑 Br x D -> 两个 SW128 box。
    auto* O_smem = Q_smem;
#pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int st_smem_o_r = r + row * 8;
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const int st_smem_o_c = j * 8 + c, f = j * 4 + row * 2;
            const int physical = (st_smem_o_c / 64) * Br * 128 +
                                 swizzle128(st_smem_o_r * 128 + (st_smem_o_c % 64) * 2);
            auto* st_smem_o = reinterpret_cast<__half2*>(reinterpret_cast<uint8_t*>(O_smem) + physical);
            *st_smem_o = __floats2half2_rn(R_O[f] / l[row], R_O[f+1] / l[row]);
        }
        if (lane_id % 4 == 0) {
            const int st_gmem_o_r = q_tile * Br + st_smem_o_r;
            LSE[(b * heads + h) * sq + st_gmem_o_r] = (m[row] + log2f(l[row])) * kLn2;
        }
    }
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int col = 0; col < D; col += 64) {
            const int ld_smem_o_r = 0, ld_smem_o_c = col;
            const int st_gmem_o_r = q_tile * Br, st_gmem_o_c = col;
            const uint32_t ld_smem_o = shared_address(O_smem + ld_smem_o_r * 64 + ld_smem_o_c / 64 * Br * 64);
            TMA_STORE_4D(&o_map, st_gmem_o_c, h, st_gmem_o_r, b, ld_smem_o);
        }
        TMA_STORE_COMMIT();
        TMA_STORE_WAIT();
    }
    sync_tile<Cluster>();
}

template <bool Cluster, bool RegisterP>
cudaError_t launch(const __half* Q, const __half* K, const __half* V, __half* O, float* LSE,
                   int batch, int heads, int sq, int sk, cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || sq <= 0 || sk <= 0 || sq % (Cluster ? 2 * Br : Br) || sk % Bc)
        return cudaErrorInvalidValue;
    alignas(64) CUtensorMap q_map{}, k_map{}, v_map{}, o_map{};
    if (make_map(q_map,Q,batch,heads,sq,Br) != CUDA_SUCCESS ||
        make_map(k_map,K,batch,heads,sk,Bc) != CUDA_SUCCESS ||
        make_map(v_map,V,batch,heads,sk,Bc) != CUDA_SUCCESS ||
        make_map(o_map,O,batch,heads,sq,Br) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    constexpr int bytes = (Br*D + 2*Bc*D + (RegisterP ? 0 : Br*Bc)) * sizeof(__half);
    auto status = cudaFuncSetAttribute(fa3_cluster_kernel<Cluster,RegisterP>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return status;
    const dim3 grid(sq / Br, batch * heads);
    if constexpr (Cluster) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim.x = 2;
        attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = grid; config.blockDim = dim3(kNumThreads);
        config.dynamicSmemBytes = bytes; config.stream = stream;
        config.attrs = &attr; config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, fa3_cluster_kernel<Cluster,RegisterP>,
                                  q_map,k_map,v_map,o_map,LSE,heads,sq,sk);
    } else {
        fa3_cluster_kernel<Cluster,RegisterP><<<grid,kNumThreads,bytes,stream>>>(q_map,k_map,v_map,o_map,LSE,heads,sq,sk);
        return cudaGetLastError();
    }
}
} // namespace fa3_cluster

extern "C" int run_fa3_cluster(const __half* Q, const __half* K, const __half* V, __half* O, float* LSE,
                               int batch, int heads, int sq, int sk, int cluster, int rs, cudaStream_t stream) {
    if (cluster) {
        if (rs) return fa3_cluster::launch<true,true>(Q,K,V,O,LSE,batch,heads,sq,sk,stream);
        return fa3_cluster::launch<true,false>(Q,K,V,O,LSE,batch,heads,sq,sk,stream);
    }
    if (rs) return fa3_cluster::launch<false,true>(Q,K,V,O,LSE,batch,heads,sq,sk,stream);
    return fa3_cluster::launch<false,false>(Q,K,V,O,LSE,batch,heads,sq,sk,stream);
}

#ifndef FA3_LIBRARY
#include "fa3_strategy_test_support.cuh"
int main() {
    for (int cluster : {0,1}) {
        for (int rs : {0,1}) {
            const char* name = cluster ? (rs?"cluster RS":"cluster SS") : (rs?"unicast RS":"unicast SS");
            fa3_test::dense<__half>(name,128,256,128,[=](auto q,auto k,auto v,auto o,auto lse,int b,int h,int sq,int sk) {
                return cudaError_t(run_fa3_cluster(q,k,v,o,lse,b,h,sq,sk,cluster,rs,nullptr));
            });
        }
    }
}
#endif
