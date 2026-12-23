#pragma once

// Hopper PTX、SW128 与 fragment 原语，与 FA3 TMA 导学使用相同布局。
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
    // cluster rank 位不属于 GMMA 14-bit start-address 字段。
    return ((address >> 4) & 0x3fffull) | (uint64_t(leading_bytes / 16) << 16) |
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
#pragma unroll 1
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

}  // namespace fa3
