#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do { \
    const cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define MBARRIER_INIT(bar) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory")
#define MBARRIER_EXPECT_TX(bar, bytes) \
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory")
#define TMA_LOAD_4D(dst, map, d, h, s, b, bar) \
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes " \
                 "[%0], [%1, {%2,%3,%4,%5}], [%6];" :: "r"(dst), "l"(map), "r"(d), "r"(h), \
                 "r"(s), "r"(b), "r"(bar) : "memory")
#define MBARRIER_WAIT(bar, phase) do { \
    asm volatile("{.reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;" \
                 "@!p bra WAIT;}" :: "r"(bar), "r"(phase) : "memory"); \
} while (0)
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WGMMA_COMMIT() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT() asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory")

// m64n128 的 C/D fragment: 每个 lane 持有 64 个 FP32 累加器。
#define WGMMA_ACC_NAMES \
    "{%0,%1,%2,%3,%4,%5,%6,%7," \
    "%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23," \
    "%24,%25,%26,%27,%28,%29,%30,%31," \
    "%32,%33,%34,%35,%36,%37,%38,%39," \
    "%40,%41,%42,%43,%44,%45,%46,%47," \
    "%48,%49,%50,%51,%52,%53,%54,%55," \
    "%56,%57,%58,%59,%60,%61,%62,%63}"
#define WGMMA_ACC_ARGS(c) \
    "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3]), \
    "+f"((c)[4]), "+f"((c)[5]), "+f"((c)[6]), "+f"((c)[7]), \
    "+f"((c)[8]), "+f"((c)[9]), "+f"((c)[10]), "+f"((c)[11]), \
    "+f"((c)[12]), "+f"((c)[13]), "+f"((c)[14]), "+f"((c)[15]), \
    "+f"((c)[16]), "+f"((c)[17]), "+f"((c)[18]), "+f"((c)[19]), \
    "+f"((c)[20]), "+f"((c)[21]), "+f"((c)[22]), "+f"((c)[23]), \
    "+f"((c)[24]), "+f"((c)[25]), "+f"((c)[26]), "+f"((c)[27]), \
    "+f"((c)[28]), "+f"((c)[29]), "+f"((c)[30]), "+f"((c)[31]), \
    "+f"((c)[32]), "+f"((c)[33]), "+f"((c)[34]), "+f"((c)[35]), \
    "+f"((c)[36]), "+f"((c)[37]), "+f"((c)[38]), "+f"((c)[39]), \
    "+f"((c)[40]), "+f"((c)[41]), "+f"((c)[42]), "+f"((c)[43]), \
    "+f"((c)[44]), "+f"((c)[45]), "+f"((c)[46]), "+f"((c)[47]), \
    "+f"((c)[48]), "+f"((c)[49]), "+f"((c)[50]), "+f"((c)[51]), \
    "+f"((c)[52]), "+f"((c)[53]), "+f"((c)[54]), "+f"((c)[55]), \
    "+f"((c)[56]), "+f"((c)[57]), "+f"((c)[58]), "+f"((c)[59]), \
    "+f"((c)[60]), "+f"((c)[61]), "+f"((c)[62]), "+f"((c)[63])

#define WGMMA_M64N128K16_FP16_SS(c, a, b) \
    asm volatile("{.reg .pred p; setp.ne.u32 p, 1, 0;" \
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 " WGMMA_ACC_NAMES \
                 ", %64, %65, p, 1, 1, 0, 0;}" : WGMMA_ACC_ARGS(c) : "l"(a), "l"(b) : "memory")
#define WGMMA_M64N128K32_FP8_SS(c, a, b) \
    asm volatile("{.reg .pred p; setp.ne.u32 p, 1, 0;" \
                 "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " WGMMA_ACC_NAMES \
                 ", %64, %65, p, 1, 1;}" : WGMMA_ACC_ARGS(c) : "l"(a), "l"(b) : "memory")
#define WGMMA_M64N128K16_FP16_RS(c, a, b) \
    asm volatile("{.reg .pred p; setp.ne.u32 p, 1, 0;" \
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 " WGMMA_ACC_NAMES \
                 ", {%64,%65,%66,%67}, %68, p, 1, 1, 1;}" : WGMMA_ACC_ARGS(c) \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory")
#define WGMMA_M64N128K32_FP8_RS(c, a, b) \
    asm volatile("{.reg .pred p; setp.ne.u32 p, 1, 0;" \
                 "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " WGMMA_ACC_NAMES \
                 ", {%64,%65,%66,%67}, %68, p, 1, 1;}" : WGMMA_ACC_ARGS(c) \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory")
#define WGMMA_FENCE_ACC(c) asm volatile("" : WGMMA_ACC_ARGS(c))

namespace fa3 {
constexpr int Br = 64, Bc = 128, D = 128, kNumThreads = 128;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t shared_address(const void* address) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(address));
}

// SW128: 128 B 一行，8 行为 1 KB，每行的 16 B sector 与 (行号 % 8) 异或。
// TMA box 内的连续维恰好 128 B；FP16 的 D=128 需要两个 box。
__device__ __forceinline__ int swizzle128(int byte) {
    return byte ^ ((byte >> 3) & 0x70);
}

__device__ __forceinline__ uint64_t descriptor(const void* ptr, int leading_bytes) {
    const uint64_t address = shared_address(ptr);
    // SW128，SBO=8*128 B；K-major 的 LBO=16 B，MN-major 的 LBO 跨 D 分片。
    return (address >> 4) | (uint64_t(leading_bytes / 16) << 16) |
           (64ull << 32) | (1ull << 62);
}

template <typename T, int Rows>
__device__ __forceinline__ void load_tile(T* smem, const CUtensorMap* map,
                                         int row, int head, int batch, uint32_t bar) {
    // TMA 每次提交 Rows x (128 B / sizeof(T)) 数据。由 T0 提交，
    // 其余线程通过同一 mbarrier 的 transaction bytes 等待完整 tile。
    constexpr int cols = 128 / sizeof(T);
#pragma unroll
    for (int col = 0; col < D; col += cols) {
        const int ld_gmem_r = row, ld_gmem_c = col;
        const int st_smem_r = 0, st_smem_c = col;
        const uint32_t st_smem = shared_address(smem + st_smem_r * cols + st_smem_c / cols * Rows * cols);
        TMA_LOAD_4D(st_smem, map, ld_gmem_c, head, ld_gmem_r, batch, bar);
    }
}

template <typename T, int Rows>
__device__ __forceinline__ uint64_t kmajor_desc(const T* ptr, int col) {
    constexpr int cols = 128 / sizeof(T);
    return descriptor(ptr + (col / cols) * Rows * cols + col % cols, 16);
}

// FP8 V: [seq, head_dim] -> [head_dim, seq]。每线程转置 4x4 字节，
// 四个 32-bit load/store；PRMT 在寄存器内完成转置。
__device__ __forceinline__ void transpose_fp8_v(const uint8_t* V_smem, uint8_t* Vt_smem, int tid) {
    constexpr int elems = Bc * D / kNumThreads;
#pragma unroll
    for (int i = 0; i < elems / 16; ++i) {
        const int tile = i * (kNumThreads / 16) + tid / 16;
        const int ld_smem_v_r = tile / (D / 16) * 16 + (tid % 16) / 4 * 4;
        const int ld_smem_v_c = tile % (D / 16) * 16 + tid % 4 * 4;
        const int st_smem_v_r = ld_smem_v_c;
        const int st_smem_v_c = ld_smem_v_r;
        uint32_t R_V[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            R_V[j] = *reinterpret_cast<const uint32_t*>(V_smem + swizzle128((ld_smem_v_r + j) * D + ld_smem_v_c));
        const uint32_t lo01 = __byte_perm(R_V[0], R_V[1], 0x5140);
        const uint32_t hi01 = __byte_perm(R_V[0], R_V[1], 0x7362);
        const uint32_t lo23 = __byte_perm(R_V[2], R_V[3], 0x5140);
        const uint32_t hi23 = __byte_perm(R_V[2], R_V[3], 0x7362);
        const uint32_t R_Vt[4] = {
            __byte_perm(lo01, lo23, 0x5410), __byte_perm(lo01, lo23, 0x7632),
            __byte_perm(hi01, hi23, 0x5410), __byte_perm(hi01, hi23, 0x7632)};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<uint32_t*>(Vt_smem + swizzle128((st_smem_v_r + j) * Bc + st_smem_v_c)) = R_Vt[j];
    }
}

__device__ __forceinline__ uint32_t pack_fp16(float lo, float hi) {
    uint32_t packed;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(lo), "f"(hi));
    return packed;
}

__device__ __forceinline__ uint32_t pack_fp8_pair(float lo, float hi) {
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(lo), "f"(hi));
    return packed;
}

// WGMMA FP8 C fragment 每 lane 两列，RS A fragment 每 lane 四列。
// 每 4 lane 将两组 8 列的 P 重新组合为 4 个连续字节。
__device__ __forceinline__ uint32_t pack_fp8_quad(float p0, float p1, float p2, float p3, int lane4) {
    const uint32_t pairs = pack_fp8_pair(p0, p1) | (pack_fp8_pair(p2, p3) << 16);
    const int source_lane = (lane4 % 2) * 2;
    const uint32_t lo = __shfl_sync(0xffffffff, pairs, source_lane, 4);
    const uint32_t hi = __shfl_sync(0xffffffff, pairs, source_lane + 1, 4);
    const int shift = (lane4 / 2) * 16;
    return ((lo >> shift) & 0xffffu) | ((hi >> shift) << 16);
}

template <typename T>
using Output = std::conditional_t<sizeof(T) == 1, __nv_bfloat16, __half>;

template <typename T, bool Split, bool Causal, bool SeparateV = false>
__global__ void fa3_tma_wgmma_kernel(
    const __grid_constant__ CUtensorMap q_map, const __grid_constant__ CUtensorMap k_map,
    const __grid_constant__ CUtensorMap v_map, Output<T>* O, float* LSE,
    float* O_partial, float* LSE_partial, int batch, int heads, int sq, int sk,
    int splits, const float* q_descale, const float* k_descale, const float* v_descale) {
    constexpr bool fp8 = sizeof(T) == 1;
    constexpr int kStages = 2;
    constexpr int kVStages = SeparateV ? 1 : kStages;
    static_assert(!SeparateV || !fp8);
    constexpr int kMmaK = fp8 ? 32 : 16;
    constexpr float p_offset = fp8 ? 8.f : 0.f;
    const int tid = threadIdx.x, head = blockIdx.y % heads, b = blockIdx.y / heads;
    const int q_tile = blockIdx.x, split = blockIdx.z;
    const int warp_id = tid / 32, lane_id = tid % 32;
    const int r = warp_id * 16 + lane_id / 4, c = (lane_id % 4) * 2;
    const int kv_tiles = sk / Bc, tiles_per_split = (kv_tiles + splits - 1) / splits;
    const int tile_begin = split * tiles_per_split;
    const int q_end = min((q_tile + 1) * Br, sq);
    const int tile_limit = Causal ? (q_end + sk - sq + Bc - 1) / Bc : kv_tiles;
    const int tile_end = min(min((split + 1) * tiles_per_split, kv_tiles), tile_limit);

    extern __shared__ __align__(1024) unsigned char shared[];
    T* Q_smem = reinterpret_cast<T*>(shared);
    T* K_smem = Q_smem + Br * D;
    T* V_smem = K_smem + kStages * Bc * D;
    T* Vt_smem = V_smem + kVStages * Bc * D;
    __shared__ __align__(8) uint64_t q_barrier, kv_barrier[kStages], v_barrier;
    const uint32_t q_bar = shared_address(&q_barrier);
    const uint32_t v_bar = shared_address(&v_barrier);
    constexpr int kv_bytes = (SeparateV ? 1 : 2) * Bc * D * sizeof(T);
    const int bh = b * heads + head;
    float scale_log2 = rsqrtf(float(D)) * kLog2E;
    float v_scale = 1.f;
    if constexpr (fp8) {
        if (q_descale) scale_log2 *= q_descale[bh];
        if (k_descale) scale_log2 *= k_descale[bh];
        if (v_descale) v_scale = v_descale[bh];
    }

    {
        if (tid == 0) {
            MBARRIER_INIT(q_bar);
#pragma unroll
            for (int stage = 0; stage < kStages; ++stage) {
                const uint32_t bar = shared_address(&kv_barrier[stage]);
                MBARRIER_INIT(bar);
            }
            if constexpr (SeparateV) MBARRIER_INIT(v_bar);
            FENCE_PROXY_ASYNC_SHARED();
            MBARRIER_EXPECT_TX(q_bar, int(Br * D * sizeof(T)));
            load_tile<T, Br>(Q_smem, &q_map, q_tile * Br, head, b, q_bar);
            if (tile_begin < tile_end) {
                const uint32_t bar = shared_address(&kv_barrier[0]);
                MBARRIER_EXPECT_TX(bar, kv_bytes);
                load_tile<T, Bc>(K_smem, &k_map, tile_begin * Bc, head, b, bar);
                if constexpr (SeparateV) {
                    MBARRIER_EXPECT_TX(v_bar, int(Bc * D * sizeof(T)));
                    load_tile<T, Bc>(V_smem, &v_map, tile_begin * Bc, head, b, v_bar);
                } else {
                    load_tile<T, Bc>(V_smem, &v_map, tile_begin * Bc, head, b, bar);
                }
            }
        }
        __syncthreads();
        MBARRIER_WAIT(q_bar, 0);
    }

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    float R_O[64] = {};
    // K 双缓冲。普通路径 K/V 同步提交两个 slot，SeparateV 路径 V 独立使用一个 slot。
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int iteration = tile - tile_begin;
        const int stage = iteration % kStages;
        const int v_stage = iteration % kVStages;
        const int phase = (iteration / kStages) % 2;
        const uint32_t bar = shared_address(&kv_barrier[stage]);
        MBARRIER_WAIT(bar, phase);

        if (tid == 0 && tile + 1 < tile_end) {
            const int next_stage = (iteration + 1) % kStages;
            const uint32_t next_bar = shared_address(&kv_barrier[next_stage]);
            MBARRIER_EXPECT_TX(next_bar, kv_bytes);
            load_tile<T, Bc>(K_smem + next_stage * Bc * D, &k_map, (tile + 1) * Bc, head, b, next_bar);
            if constexpr (!SeparateV)
                load_tile<T, Bc>(V_smem + next_stage * Bc * D, &v_map, (tile + 1) * Bc, head, b, next_bar);
        }

        float R_S[64] = {};
        {
            WGMMA_FENCE_ACC(R_S);
            WGMMA_FENCE();
#pragma unroll
            for (int k = 0; k < D; k += kMmaK) {
                const int ld_smem_q_c = k, ld_smem_k_c = k;
                const int ld_smem_q_r = 0;
                const uint64_t desc_q = kmajor_desc<T, Br>(Q_smem + ld_smem_q_r * (128 / sizeof(T)), ld_smem_q_c);
                const uint64_t desc_k = kmajor_desc<T, Bc>(K_smem + stage * Bc * D, ld_smem_k_c);
                if constexpr (fp8) WGMMA_M64N128K32_FP8_SS(R_S, desc_q, desc_k);
                else WGMMA_M64N128K16_FP16_SS(R_S, desc_q, desc_k);
            }
            WGMMA_COMMIT();
            if constexpr (fp8) {
                // FP8 GMMA 的 B 仅支持 K-major，转置与 QK 异步执行。
                transpose_fp8_v(reinterpret_cast<const uint8_t*>(V_smem + v_stage * Bc * D),
                                 reinterpret_cast<uint8_t*>(Vt_smem), tid);
                FENCE_PROXY_ASYNC_SHARED();
            }
            WGMMA_WAIT();
            WGMMA_FENCE_ACC(R_S);
        }

        {
            // 每 lane 2 行 x 每行 32 列。每 4 个 lane 完成一行的 max/sum。
#pragma unroll
            for (int row = 0; row < 2; ++row) {
                const int q_row = min(q_tile * Br + r + row * 8, sq - 1);
                const int diagonal = Causal ? q_row + sk - sq : sk - 1;
                float max_part[4] = {m[row], m[row], m[row], m[row]};
#pragma unroll
                for (int j = 0; j < Bc / 8; ++j) {
                    const int k_col = tile * Bc + j * 8 + c;
                    const int f = j * 4 + row * 2;
                    if constexpr (Causal) {
                        R_S[f] = k_col <= diagonal ? R_S[f] * scale_log2 : -INFINITY;
                        R_S[f + 1] = k_col + 1 <= diagonal ? R_S[f + 1] * scale_log2 : -INFINITY;
                    } else {
                        R_S[f] *= scale_log2;
                        R_S[f + 1] *= scale_log2;
                    }
                    max_part[j % 4] = fmaxf(max_part[j % 4], fmaxf(R_S[f], R_S[f + 1]));
                }
                float m_new = fmaxf(fmaxf(max_part[0], max_part[1]), fmaxf(max_part[2], max_part[3]));
                m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 2, 4));
                m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 1, 4));
                const float scale_o = exp2_approx(m[row] - m_new);
                const float max_shifted = m_new - p_offset;
                float sum_part[4] = {};
#pragma unroll
                for (int j = 0; j < Bc / 8; ++j) {
                    const int f = j * 4 + row * 2;
                    R_S[f] = exp2_approx(R_S[f] - max_shifted);
                    R_S[f + 1] = exp2_approx(R_S[f + 1] - max_shifted);
                    sum_part[j % 4] += R_S[f] + R_S[f + 1];
                    R_O[f] *= scale_o;
                    R_O[f + 1] *= scale_o;
                }
                float sum = (sum_part[0] + sum_part[1]) + (sum_part[2] + sum_part[3]);
                sum += __shfl_xor_sync(0xffffffff, sum, 2, 4);
                sum += __shfl_xor_sync(0xffffffff, sum, 1, 4);
                l[row] = l[row] * scale_o + sum;
                m[row] = m_new;
            }
        }

        {
            if constexpr (fp8) __syncthreads();  // Vt 的所有写入先于 PV。
            // FP16 多 tile 时 K 用双缓冲，V 只占一个 slot。
            // QK / Softmax 期间可等待下一块 V 的 TMA，降低每 CTA 的 SMem。
            if constexpr (SeparateV) MBARRIER_WAIT(v_bar, iteration % 2);
            WGMMA_FENCE_ACC(R_O);
            WGMMA_FENCE();
#pragma unroll
            for (int k = 0; k < Bc; k += kMmaK) {
                uint32_t R_P[4];
                const int j = k / 8 * 4;
                if constexpr (fp8) {
                    const int lane4 = lane_id % 4;
                    R_P[0] = pack_fp8_quad(R_S[j], R_S[j+1], R_S[j+4], R_S[j+5], lane4);
                    R_P[1] = pack_fp8_quad(R_S[j+2], R_S[j+3], R_S[j+6], R_S[j+7], lane4);
                    R_P[2] = pack_fp8_quad(R_S[j+8], R_S[j+9], R_S[j+12], R_S[j+13], lane4);
                    R_P[3] = pack_fp8_quad(R_S[j+10], R_S[j+11], R_S[j+14], R_S[j+15], lane4);
                    const uint64_t desc_v = kmajor_desc<T, D>(Vt_smem, k);
                    WGMMA_M64N128K32_FP8_RS(R_O, R_P, desc_v);
                } else {
                    R_P[0] = pack_fp16(R_S[j], R_S[j+1]);
                    R_P[1] = pack_fp16(R_S[j+2], R_S[j+3]);
                    R_P[2] = pack_fp16(R_S[j+4], R_S[j+5]);
                    R_P[3] = pack_fp16(R_S[j+6], R_S[j+7]);
                    // FP16 PV 的 B 为 MN-major，直接消费 V TMA 布局。
                    const int ld_smem_v_r = k, ld_smem_v_c = 0;
                    const uint64_t desc_v = descriptor(V_smem + v_stage * Bc * D +
                                                       ld_smem_v_r * (128 / sizeof(T)) + ld_smem_v_c, Bc * 128);
                    WGMMA_M64N128K16_FP16_RS(R_O, R_P, desc_v);
                }
            }
            WGMMA_COMMIT();
            WGMMA_WAIT();
            WGMMA_FENCE_ACC(R_O);
        }
        __syncthreads();  // 所有 consumer 已释放当前 K/V slot，下一轮可重用。
        if constexpr (SeparateV) {
            if (tid == 0 && tile + 1 < tile_end) {
                MBARRIER_EXPECT_TX(v_bar, int(Bc * D * sizeof(T)));
                load_tile<T, Bc>(V_smem, &v_map, (tile + 1) * Bc, head, b, v_bar);
            }
        }
    }

    // 输出仍为 WGMMA fragment：每 lane 2 行 x 32 列。
#pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int st_gmem_o_r = q_tile * Br + r + row * 8;
        if (st_gmem_o_r < sq) {
            const float norm = l[row] > 0.f ? v_scale / l[row] : 0.f;
            const float logsumexp = (m[row] + log2f(l[row]) - p_offset) * kLn2;
#pragma unroll
            for (int j = 0; j < D / 8; ++j) {
                const int st_gmem_o_c = j * 8 + c;
                const int f = j * 4 + row * 2;
                const float o0 = R_O[f] * norm, o1 = R_O[f+1] * norm;
                if constexpr (Split) {
                    float* st_gmem_o = O_partial + ((split * batch * heads + bh) * sq + st_gmem_o_r) * D + st_gmem_o_c;
                    *reinterpret_cast<float2*>(st_gmem_o) = make_float2(o0, o1);
                } else if constexpr (SeparateV) {
                    // K/V 流水线结束后，复用 shared memory 作为 O 的重排 scratch。
                    const int st_smem_o_r = r + row * 8;
                    const int st_smem_o_c = st_gmem_o_c;
                    auto* st_smem_o = shared + swizzle128((st_smem_o_r * D + st_smem_o_c) * sizeof(Output<T>));
                    *reinterpret_cast<__half2*>(st_smem_o) = __floats2half2_rn(o0, o1);
                } else {
                    auto* st_gmem_o = O + ((b * sq + st_gmem_o_r) * heads + head) * D + st_gmem_o_c;
                    if constexpr (fp8)
                        *reinterpret_cast<__nv_bfloat162*>(st_gmem_o) = __floats2bfloat162_rn(o0, o1);
                    else
                        *reinterpret_cast<__half2*>(st_gmem_o) = __floats2half2_rn(o0, o1);
                }
            }
            if (lane_id % 4 == 0) {
                if constexpr (Split) LSE_partial[(split * batch * heads + bh) * sq + st_gmem_o_r] = logsumexp;
                else LSE[bh * sq + st_gmem_o_r] = logsumexp;
            }
        }
    }
    if constexpr (SeparateV) {
        __syncthreads();
        // WGMMA fragment -> swizzled scratch -> 每线程 16 B 的合并写回。
        constexpr int elems = Br * D / kNumThreads;
        constexpr int vector_elems = 16 / sizeof(Output<T>);
#pragma unroll
        for (int i = 0; i < elems / vector_elems; ++i) {
            const int elem = (i * kNumThreads + tid) * vector_elems;
            const int ld_smem_o_r = elem / D, ld_smem_o_c = elem % D;
            const int st_gmem_o_r = q_tile * Br + ld_smem_o_r, st_gmem_o_c = ld_smem_o_c;
            if (st_gmem_o_r < sq) {
                const auto* ld_smem_o = shared + swizzle128((ld_smem_o_r * D + ld_smem_o_c) * sizeof(Output<T>));
                auto* st_gmem_o = O + ((b * sq + st_gmem_o_r) * heads + head) * D + st_gmem_o_c;
                *reinterpret_cast<uint4*>(st_gmem_o) = *reinterpret_cast<const uint4*>(ld_smem_o);
            }
        }
    }
}

template <typename Out>
__global__ void fa3_split_combine(const float* O_partial, const float* LSE_partial, Out* O,
                                  float* LSE, int batch, int heads, int sq, int splits) {
    const int row = blockIdx.x % sq, bh = blockIdx.x / sq;
    const int batch_id = bh / heads, head = bh % heads;
    const int elems = D / kNumThreads;
    const int ld_gmem_o_r = row, ld_gmem_o_c = threadIdx.x * elems;
    const int partial_stride = batch * heads * sq;
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, LSE_partial[s * partial_stride + bh * sq + row]);
    float l = 0.f, R_O = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float w = __expf(LSE_partial[s * partial_stride + bh * sq + row] - m);
        const float* ld_gmem_o = O_partial + ((s * partial_stride + bh * sq + ld_gmem_o_r) * D + ld_gmem_o_c);
        R_O += w * ld_gmem_o[0];
        l += w;
    }
    const int st_gmem_o_r = row, st_gmem_o_c = threadIdx.x * elems;
    auto* st_gmem_o = O + ((batch_id * sq + st_gmem_o_r) * heads + head) * D + st_gmem_o_c;
    st_gmem_o[0] = Out(R_O / l);
    if (threadIdx.x == 0) LSE[bh * sq + row] = m + logf(l);
}

template <typename T>
CUresult make_map(CUtensorMap& map, const T* data, int batch, int heads, int seq, int rows) {
    constexpr bool fp8 = sizeof(T) == 1;
    constexpr int cols = 128 / sizeof(T);
    uint64_t dims[] = {D, uint64_t(heads), uint64_t(seq), uint64_t(batch)};
    uint64_t strides[] = {D * sizeof(T), uint64_t(D) * heads * sizeof(T),
                          uint64_t(D) * heads * seq * sizeof(T)};
    uint32_t box[] = {cols, 1, uint32_t(rows), 1}, steps[] = {1, 1, 1, 1};
    return cuTensorMapEncodeTiled(&map, fp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                                  4, const_cast<T*>(data), dims, strides, box, steps,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <typename T, bool Split, bool Causal, bool SeparateV = false>
cudaError_t launch(const T* Q, const T* K, const T* V, Output<T>* O, float* LSE,
                   float* O_partial, float* LSE_partial, int batch, int heads, int sq, int sk,
                   int splits, const float* q_descale, const float* k_descale, const float* v_descale,
                   cudaStream_t stream) {
    constexpr int kStages = 2;
    constexpr int kVStages = SeparateV ? 1 : kStages;
    if (batch <= 0 || heads <= 0 || sq <= 0 || sq > sk || sk % Bc || splits <= 0 || splits > sk / Bc ||
        (Split && sq != 1) || (!Split && splits != 1) ||
        !Q || !K || !V || !O || !LSE || (Split && (!O_partial || !LSE_partial)))
        return cudaErrorInvalidValue;
    alignas(64) CUtensorMap q_map{}, k_map{}, v_map{};
    if (make_map(q_map, Q, batch, heads, sq, Br) != CUDA_SUCCESS ||
        make_map(k_map, K, batch, heads, sk, Bc) != CUDA_SUCCESS ||
        make_map(v_map, V, batch, heads, sk, Bc) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    constexpr int shared_bytes = (Br * D + (kStages + kVStages) * Bc * D + (sizeof(T) == 1 ? D * Bc : 0)) * sizeof(T);
    cudaError_t error = cudaFuncSetAttribute(fa3_tma_wgmma_kernel<T, Split, Causal, SeparateV>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (error != cudaSuccess) return error;
    const dim3 grid((sq + Br - 1) / Br, batch * heads, splits);
    fa3_tma_wgmma_kernel<T, Split, Causal, SeparateV><<<grid, kNumThreads, shared_bytes, stream>>>(
        q_map, k_map, v_map, O, LSE, O_partial, LSE_partial, batch, heads, sq, sk, splits,
        q_descale, k_descale, v_descale);
    error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    if constexpr (Split) {
        fa3_split_combine<Output<T>><<<batch * heads * sq, kNumThreads, 0, stream>>>(O_partial, LSE_partial, O, LSE, batch, heads, sq, splits);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <typename T>
cudaError_t run(const void* Q, const void* K, const void* V, void* O, float* LSE, float* O_partial, float* LSE_partial,
                int batch, int heads, int sq, int sk, int splits, bool causal, const float* q_descale,
                const float* k_descale, const float* v_descale, cudaStream_t stream) {
    auto* output = static_cast<Output<T>*>(O);
    const auto* q = static_cast<const T*>(Q);
    const auto* k = static_cast<const T*>(K);
    const auto* v = static_cast<const T*>(V);
    // 单 Q 的 bottom-right causal mask 覆盖全部 KV，可跳过逐元素 mask。
    if (splits > 1)
        return launch<T, true, false>(q, k, v, output, LSE, O_partial, LSE_partial, batch, heads, sq, sk, splits,
                                     q_descale, k_descale, v_descale, stream);
    if (causal)
        return launch<T, false, true>(q, k, v, output, LSE, O_partial, LSE_partial, batch, heads, sq, sk, splits,
                                      q_descale, k_descale, v_descale, stream);
    // FP16 长 Prefill 以更小的 SMem 获得 2 CTA/SM，且使用合并 O 写回。
    if constexpr (sizeof(T) == 2) {
        if (sq >= 128)
            return launch<T, false, false, true>(q, k, v, output, LSE, O_partial, LSE_partial, batch, heads, sq, sk, splits,
                                             q_descale, k_descale, v_descale, stream);
    }
    return launch<T, false, false>(q, k, v, output, LSE, O_partial, LSE_partial, batch, heads, sq, sk, splits,
                                   q_descale, k_descale, v_descale, stream);
}
}  // namespace fa3

extern "C" int run_fa3_cuda(const void* Q, const void* K, const void* V, void* O, float* LSE, float* O_partial,
                             float* LSE_partial, int batch, int heads, int sq, int sk, int splits, int fp8, int causal,
                             const float* q_descale, const float* k_descale, const float* v_descale, cudaStream_t stream) {
    if (fp8)
        return fa3::run<__nv_fp8_e4m3>(Q, K, V, O, LSE, O_partial, LSE_partial, batch, heads, sq, sk, splits, causal,
                                       q_descale, k_descale, v_descale, stream);
    return fa3::run<__half>(Q, K, V, O, LSE, O_partial, LSE_partial, batch, heads, sq, sk, splits, causal,
                                   q_descale, k_descale, v_descale, stream);
}

#ifndef FA3_LIBRARY
namespace {
template <typename T>
T* allocate(size_t count) {
    T* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

template <typename T>
void host_input(std::vector<T>& values, uint32_t& state) {
    for (auto& value : values) {
        state = 1664525u * state + 1013904223u;
        value = T(float(int((state >> 16) & 0xffff) - 32768) / 16384.f);
    }
}

template <typename T>
T* upload(const std::vector<T>& host) {
    T* device = allocate<T>(host.size());
    CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

template <typename T>
void verify(int sq, int sk, int splits, bool causal) {
    using Out = fa3::Output<T>;
    constexpr int B = 1, H = 2, D = fa3::D;
    std::vector<T> q(B * sq * H * D), k(B * sk * H * D), v(k.size());
    uint32_t seed = 137;
    host_input(q, seed);
    host_input(k, seed);
    host_input(v, seed);
    T* Q = upload(q);
    T* K = upload(k);
    T* V = upload(v);
    Out* O = allocate<Out>(q.size());
    float* lse = allocate<float>(B * H * sq);
    float* partial = splits > 1 ? allocate<float>(splits * q.size()) : nullptr;
    float* partial_lse = splits > 1 ? allocate<float>(splits * B * H * sq) : nullptr;
    constexpr bool fp8 = sizeof(T) == 1;
    const std::vector<float> q_scale{0.75f, 1.25f}, k_scale{1.5f, 0.5f}, v_scale{0.5f, 1.5f};
    float* q_descale = fp8 ? upload(q_scale) : nullptr;
    float* k_descale = fp8 ? upload(k_scale) : nullptr;
    float* v_descale = fp8 ? upload(v_scale) : nullptr;
    CUDA_CHECK(fa3::run<T>(Q, K, V, O, lse, partial, partial_lse, B, H, sq, sk, splits,
                          causal, q_descale, k_descale, v_descale, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<Out> o(q.size());
    std::vector<float> actual_lse(B * H * sq);
    CUDA_CHECK(cudaMemcpy(o.data(), O, o.size() * sizeof(Out), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(actual_lse.data(), lse, actual_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_error = 0, max_lse_error = 0;
    // Independent double-precision CPU attention, including causal alignment.
    for (int h = 0; h < H; ++h) {
        for (int row : {0, sq / 2, sq - 1}) {
            const int valid = causal ? row + sk - sq + 1 : sk;
            std::vector<double> weights(valid);
            double total = 0;
            for (int n = 0; n < valid; ++n) {
                double score = 0;
                for (int d = 0; d < D; ++d)
                    score += double(float(q[(row * H + h) * D + d])) * float(k[(n * H + h) * D + d]);
                if constexpr (fp8) score *= q_scale[h] * k_scale[h];
                weights[n] = std::exp(score / std::sqrt(double(D)));
                total += weights[n];
            }
            for (int d = 0; d < D; ++d) {
                double reference = 0;
                for (int n = 0; n < valid; ++n)
                    reference += weights[n] * double(float(v[(n * H + h) * D + d]));
                if constexpr (fp8) reference *= v_scale[h];
                const double actual = float(o[(row * H + h) * D + d]);
                assert(std::isfinite(actual));
                max_error = std::max(max_error, std::abs(actual - reference / total));
            }
            assert(std::isfinite(actual_lse[h * sq + row]));
            max_lse_error = std::max(max_lse_error, std::abs(double(actual_lse[h * sq + row]) - std::log(total)));
        }
    }
    std::printf("%s Q=%d K=%d splits=%d max_abs=%g max_lse_abs=%g\n",
                fp8 ? "E4M3" : "FP16", sq, sk, splits, max_error, max_lse_error);
    assert(max_error < (fp8 ? 0.08 : 0.003));
    assert(max_lse_error < (fp8 ? 0.004 : 0.00002));
    CUDA_CHECK(cudaFree(Q));
    CUDA_CHECK(cudaFree(K));
    CUDA_CHECK(cudaFree(V));
    CUDA_CHECK(cudaFree(O));
    CUDA_CHECK(cudaFree(lse));
    if (partial) CUDA_CHECK(cudaFree(partial));
    if (partial_lse) CUDA_CHECK(cudaFree(partial_lse));
    if constexpr (fp8) {
        CUDA_CHECK(cudaFree(q_descale));
        CUDA_CHECK(cudaFree(k_descale));
        CUDA_CHECK(cudaFree(v_descale));
    }
}
}  // namespace

int main() {
    verify<__half>(64, 128, 1, true);
    verify<__half>(256, 512, 1, false);
    verify<__half>(1, 4096, 4, true);
    verify<__nv_fp8_e4m3>(64, 128, 1, true);
    verify<__nv_fp8_e4m3>(256, 512, 1, false);
    verify<__nv_fp8_e4m3>(1, 4096, 4, true);
}
#endif
