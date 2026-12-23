#include "fa3_ws_math.cuh"

#define MBARRIER_INIT_COUNT(bar, count) \
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory")
#define MBARRIER_INVAL(bar) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory")
#define MBARRIER_ARRIVE(bar) \
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory")
#define SETMAXNREG_DEC(n) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(n))
#define SETMAXNREG_INC(n) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(n))
#define BAR_SYNC_WG(id) asm volatile("bar.sync %0, 256;" :: "r"(id) : "memory")
#define BAR_ARRIVE_WG(id) asm volatile("bar.arrive %0, 256;" :: "r"(id) : "memory")
#define BAR_SYNC_PRODUCER() asm volatile("bar.sync 1, 128;" ::: "memory")
#define CP_ASYNC_CG(dst, src, bytes) \
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory")
#define CP_ASYNC_COMMIT() asm volatile("cp.async.commit_group;" ::: "memory")
#define CP_ASYNC_WAIT() asm volatile("cp.async.wait_group 0;" ::: "memory")

namespace fa3_ws {
using namespace fa3;

struct Task {
    int batch, head, q_tile, split;
};

// metadata[0] 是原子工作队列，metadata[1..B+1] 是有效 Q tile 的前缀和。
__global__ void prepare_tasks(const Params p, int tile_m) {
    if (threadIdx.x == 0) {
        p.metadata[0] = 0;
        p.metadata[1] = 0;
        int count = 0;
        for (int b = 0; b < p.batch; ++b) {
            const int sq = p.cu_q ? p.cu_q[b + 1] - p.cu_q[b] : p.sq;
            count += (sq + tile_m - 1) / tile_m * p.heads * p.splits;
            p.metadata[b + 2] = count;
        }
    }
}

template <bool Dynamic, int TileM>
__device__ __forceinline__ bool get_task(const Params& p, int id, Task& task) {
    int b, local, q_tiles;
    if constexpr (Dynamic) {
        if (id >= p.metadata[p.batch + 1]) return false;
        b = 0;
        while (id >= p.metadata[b + 2]) ++b;
        local = id - p.metadata[b + 1];
        q_tiles = (p.metadata[b + 2] - p.metadata[b + 1]) / (p.heads * p.splits);
    } else {
        q_tiles = (p.sq + TileM - 1) / TileM;
        const int per_batch = q_tiles * p.heads * p.splits;
        if (id >= per_batch * p.batch) return false;
        b = id / per_batch;
        local = id % per_batch;
    }
    // causal/局部注意力的 Q tile 逆序遍历，先安排 KV 较长的任务。
    const int q_tile = local / (p.heads * p.splits);
    task = {b, local / p.splits % p.heads, p.causal ? q_tiles - 1 - q_tile : q_tile, local % p.splits};
    return true;
}

template <typename T, bool PageOne, bool Wait = true>
__device__ __forceinline__ void load_paged_kv_cp_async(T* K_smem, T* V_smem, const Params& p,
                                                      int kv_row, int sk, int b, int h, int tid) {
    // 每 lane 负责相同 K/V 坐标的 16 B sector，K/V 同组提交，避免两次 wait。
    // page_size=1 的 decode 直接以 token 查表，其他小 page 计算页内偏移。
    constexpr int elems = Bc * D / kNumThreads;
    constexpr int vector_elems = 16 / sizeof(T), cols = 128 / sizeof(T);
    const T* K=static_cast<const T*>(p.K);
    const T* V=static_cast<const T*>(p.V);
#pragma unroll 1
    for (int i = 0; i < elems / vector_elems; ++i) {
        const int elem = (i * kNumThreads + tid) * vector_elems;
        const int st_smem_k_r = elem / D, st_smem_k_c = elem % D;
        const int ld_gmem_k_r = kv_row + st_smem_k_r, ld_gmem_k_c = st_smem_k_c;
        const bool valid = ld_gmem_k_r < sk;
        int page = 0, page_row = 0;
        if (valid) {
            if constexpr (PageOne) page=p.page_table[b*p.pages_per_batch+ld_gmem_k_r];
            else {page=p.page_table[b*p.pages_per_batch+ld_gmem_k_r/p.page_size];page_row=ld_gmem_k_r%p.page_size;}
        }
        const int page_size = PageOne ? 1 : p.page_size;
        const int offset=((page*page_size+page_row)*p.heads+h)*D+ld_gmem_k_c;
        const int physical=(st_smem_k_c/cols)*Bc*128+swizzle128(st_smem_k_r*128+(st_smem_k_c%cols)*sizeof(T));
        const T* ld_gmem_k=K+offset;
        const uint32_t st_smem_k=shared_address(K_smem)+physical;
        const T* ld_gmem_v=V+offset;
        const uint32_t st_smem_v=shared_address(V_smem)+physical;
        CP_ASYNC_CG(st_smem_k,ld_gmem_k,valid?16:0);
        CP_ASYNC_CG(st_smem_v,ld_gmem_v,valid?16:0);
    }
    CP_ASYNC_COMMIT();
    if constexpr (Wait) CP_ASYNC_WAIT();
}

struct alignas(8) Pipeline {
    uint64_t q_full;
    uint64_t k_full[2], k_empty[2];
    uint64_t v_full[2], v_empty[2];
    uint64_t v_raw[2]; // FP8 TMA V -> producer transpose -> v_full
};

template <int Groups>
__device__ __forceinline__ void CTA_SYNC() {
    asm volatile("bar.sync 0, %0;" :: "n"((Groups + 1) * 128) : "memory");
}

struct WorkInfo {
    Task task;
    int sq, sk, q_begin, begin, count;
};

template <int ConsumerGroups, bool Dynamic, bool Mask, bool Producer>
__device__ __forceinline__ bool next_work(const Params& p, int work, Pipeline& pipe, int& task_id, WorkInfo& info) {
    constexpr int TileM = ConsumerGroups * Br;
    const int tid = threadIdx.x;
    if constexpr (Producer) if (tid == 0) {
        if (work != blockIdx.x) {
            MBARRIER_INVAL(shared_address(&pipe.q_full));
#pragma unroll
            for (int slot = 0; slot < 2; ++slot) {
                MBARRIER_INVAL(shared_address(&pipe.k_full[slot]));
                MBARRIER_INVAL(shared_address(&pipe.v_full[slot]));
                MBARRIER_INVAL(shared_address(&pipe.v_raw[slot]));
                MBARRIER_INVAL(shared_address(&pipe.k_empty[slot]));
                MBARRIER_INVAL(shared_address(&pipe.v_empty[slot]));
            }
        }
        task_id = Dynamic ? atomicAdd(p.metadata, 1) : work;
        MBARRIER_INIT(shared_address(&pipe.q_full));
#pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
            MBARRIER_INIT(shared_address(&pipe.k_full[slot]));
            MBARRIER_INIT(shared_address(&pipe.v_full[slot]));
            MBARRIER_INIT(shared_address(&pipe.v_raw[slot]));
            MBARRIER_INIT_COUNT(shared_address(&pipe.k_empty[slot]), ConsumerGroups);
            MBARRIER_INIT_COUNT(shared_address(&pipe.v_empty[slot]), ConsumerGroups);
        }
        FENCE_PROXY_ASYNC_SHARED();
    }
    CTA_SYNC<ConsumerGroups>();
    Task task;
    const int uniform_task = Dynamic ? __shfl_sync(0xffffffff, task_id, 0) : work;
    if (!get_task<Dynamic, TileM>(p, uniform_task, task)) return false;

    const int b = task.batch;
    const int sq = p.cu_q ? p.cu_q[b+1] - p.cu_q[b] : p.sq;
    const int sk = p.used_k ? p.used_k[b] + p.new_len : (p.cu_k ? p.cu_k[b+1] - p.cu_k[b] : p.sk);
    const int q_begin = task.q_tile * TileM;
    const int q_end = min(q_begin + TileM, sq);
    const int tile_count = (sk + Bc - 1) / Bc;
    const int split_tiles = (tile_count + p.splits - 1) / p.splits;
    int begin = task.split * split_tiles, end = min((task.split + 1) * split_tiles, tile_count);
    if constexpr (Mask) {
        if (p.causal) end = min(end, max(0, (q_end + sk - sq + Bc - 1) / Bc));
        if (p.window_left >= 0) begin = max(begin, max(0, (q_begin + sk - sq - p.window_left) / Bc));
        if (p.window_right >= 0) end = min(end, max(0, (q_end + sk - sq + p.window_right + Bc - 1) / Bc));
    }
    const int count = max(0, end - begin);

    info = {task, sq, sk, q_begin, begin, count};
    return true;
}

// Producer: 128 lanes 专用于 TMA / cp.async / FP8 V transpose。
// Consumer: 1~2 个 warpgroup 各计算 64 个 Q 行，独立 WGMMA fragment。
// Persistent CTA 在任务边界同步；任务内部仅通过 full/empty mbarrier 交换 slot。
template <typename T, int ConsumerGroups, bool Dynamic, bool Mask, bool PingPong>
__global__ __launch_bounds__((ConsumerGroups + 1) * 128, 1)
void fa3_ws_kernel(const __grid_constant__ CUtensorMap q_map,
                   const __grid_constant__ CUtensorMap k_map,
                   const __grid_constant__ CUtensorMap v_map, const __grid_constant__ Params p) {
    constexpr bool fp8 = sizeof(T) == 1;
    constexpr int TileM = ConsumerGroups * Br;
    constexpr int tile_bytes = Bc * D * sizeof(T);
    constexpr float p_offset = fp8 ? 8.f : 0.f;
    const int tid = threadIdx.x, lane = tid % 128;
    // 将 role 显式广播为 warp-uniform，避免编译器把 producer/consumer 分支视为 lane divergence。
    const int group = __shfl_sync(0xffffffff, tid / 128, 0);
    extern __shared__ __align__(1024) unsigned char shared[];
    T* Q_smem = reinterpret_cast<T*>(shared);
    T* K_smem = Q_smem + TileM * D;
    T* V_smem = K_smem + 2 * Bc * D;
    T* Vt_smem = V_smem + (p.v_colmajor ? 0 : 2 * Bc * D);
    __shared__ Pipeline pipe;
    __shared__ int task_id;

    // 分支保持到 kernel 结束，producer/consumer 的寄存器生命周期不再交叉。
    if (group == 0) {
        SETMAXNREG_DEC(40);
        for (int work = blockIdx.x;; work += gridDim.x) {
            WorkInfo info;
            if (!next_work<ConsumerGroups, Dynamic, Mask, true>(p, work, pipe, task_id, info)) return;
            const int b = info.task.batch, h = info.task.head;
            const int sk = info.sk, begin = info.begin, count = info.count;
            const int q_global = (p.cu_q ? p.cu_q[b] : 0) + info.q_begin;
            const int q_batch = p.cu_q ? 0 : b;
            if (lane == 0) {
                const uint32_t bar = shared_address(&pipe.q_full);
                MBARRIER_EXPECT_TX(bar, int(TileM * D * sizeof(T)));
                load_tile<T, TileM>(Q_smem, &q_map, q_global, h, q_batch, bar);
            }
            for (int i = 0; i < count; ++i) {
                const int slot = i % 2, phase = i / 2 % 2;
                const int kv_row = (begin + i) * Bc;
                const uint32_t k_full = shared_address(&pipe.k_full[slot]);
                const uint32_t v_full = shared_address(&pipe.v_full[slot]);
                const uint32_t v_raw = shared_address(&pipe.v_raw[slot]);
                if (i >= 2) {
                    MBARRIER_WAIT(shared_address(&pipe.k_empty[slot]), phase ^ 1);
                    MBARRIER_WAIT(shared_address(&pipe.v_empty[slot]), phase ^ 1);
                }
                T* K_slot = K_smem + slot * Bc * D;
                T* V_slot = V_smem + slot * Bc * D;
                if (p.page_size && p.page_size % Bc != 0) {
                    if (p.page_size == 1) load_paged_kv_cp_async<T,true>(K_slot,V_slot,p,kv_row,sk,b,h,lane);
                    else load_paged_kv_cp_async<T,false>(K_slot,V_slot,p,kv_row,sk,b,h,lane);
                    FENCE_PROXY_ASYNC_SHARED();
                    BAR_SYNC_PRODUCER();
                    if (lane == 0) {
                        MBARRIER_ARRIVE(k_full);
                        if constexpr (!fp8) MBARRIER_ARRIVE(v_full);
                    }
                } else {
                    if (lane == 0) {
                        int ld_gmem_k_r = (p.cu_k ? p.cu_k[b] : 0) + kv_row;
                        int ld_batch = p.cu_k ? 0 : b;
                        if (p.page_size) {
                            ld_batch = p.page_table[b * p.pages_per_batch + kv_row / p.page_size];
                            ld_gmem_k_r = kv_row % p.page_size;
                        }
                        MBARRIER_EXPECT_TX(k_full, tile_bytes);
                        load_tile<T, Bc>(K_slot, &k_map, ld_gmem_k_r, h, ld_batch, k_full);
                        if (p.v_colmajor) {
                            // FP8 V 已按 [B,H,D,Sk] 存储；TMA 直接生成 [D,Bc] K-major。
                            const int ld_gmem_v_r = 0, ld_gmem_v_c = kv_row;
                            const uint32_t st_smem_v = shared_address(V_slot);
                            MBARRIER_EXPECT_TX(v_full, tile_bytes);
                            TMA_LOAD_4D(st_smem_v,&v_map,ld_gmem_v_c,ld_gmem_v_r,h,b,v_full);
                        } else {
                            const uint32_t bar = fp8 ? v_raw : v_full;
                            MBARRIER_EXPECT_TX(bar, tile_bytes);
                            load_tile<T, Bc>(V_slot, &v_map, ld_gmem_k_r, h, ld_batch, bar);
                        }
                    }
                    if constexpr (fp8) { if (!p.v_colmajor) MBARRIER_WAIT(v_raw, phase); }
                }
                if constexpr (fp8) if (!p.v_colmajor) {
                    transpose_fp8_v(reinterpret_cast<const uint8_t*>(V_slot),
                                     reinterpret_cast<uint8_t*>(Vt_smem + slot * Bc * D), lane);
                    FENCE_PROXY_ASYNC_SHARED();
                    BAR_SYNC_PRODUCER();
                    if (lane == 0) MBARRIER_ARRIVE(v_full);
                }
            }
            CTA_SYNC<ConsumerGroups>();
            if constexpr (!Dynamic) { if (p.splits > 1) return; }
        }
    } else {
        if constexpr (ConsumerGroups == 2) { SETMAXNREG_INC(232); }
        else { SETMAXNREG_INC(248); }
        for (int work = blockIdx.x;; work += gridDim.x) {
            WorkInfo info;
            if (!next_work<ConsumerGroups, Dynamic, Mask, false>(p, work, pipe, task_id, info)) return;
            const Task task = info.task;
            const int b = task.batch, h = task.head, bh = b * p.heads + h;
            const int sq = info.sq, sk = info.sk, q_begin = info.q_begin, begin = info.begin, count = info.count;
            const int consumer = __shfl_sync(0xffffffff, group - 1, 0), lane_id = lane % 32, warp_id = lane / 32;
            const int r = consumer * Br + warp_id * 16 + lane_id / 4, c = (lane_id % 4) * 2;
            float scale_log2 = rsqrtf(float(D)) * kLog2E, v_scale = 1.f;
            if constexpr (fp8) {
                if (p.q_descale) scale_log2 *= p.q_descale[bh];
                if (p.k_descale) scale_log2 *= p.k_descale[bh];
                if (p.v_descale) v_scale = p.v_descale[bh];
            }
            float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
            float R_O[64] = {};
            float rescale[2];
            MBARRIER_WAIT(shared_address(&pipe.q_full), 0);
            for (int i = 0; i < count; ++i) {
                const int slot = i % 2, phase = i / 2 % 2;
                float R_S[64] = {};
                MBARRIER_WAIT(shared_address(&pipe.k_full[slot]), phase);
                // 两个 consumer WG 的 QK / PV 交替获得发射次序，Softmax 期间让出 Tensor Core。
                if constexpr (ConsumerGroups == 2 && PingPong) {
                    if (p.pingpong && (consumer == 1 || i > 0)) BAR_SYNC_WG(2 + consumer);
                }
                issue_qk<T, TileM>(R_S, Q_smem, K_smem + slot * Bc * D, consumer);
                WGMMA_WAIT_GROUP(0);
                WGMMA_FENCE_ACC(R_S);
                if constexpr (ConsumerGroups == 2 && PingPong) {
                    if (p.pingpong) BAR_ARRIVE_WG(3 - consumer);
                }
                if (lane == 0) MBARRIER_ARRIVE(shared_address(&pipe.k_empty[slot]));
                const int k_row=(begin+i)*Bc;
                if constexpr (Mask) {
                    // 整个 tile 都有效时走无 mask 的 softmax，decode 长 KV 只在尾块判定。
                    const int first_diag=q_begin+sk-sq, last_diag=min(q_begin+TileM,sq)-1+sk-sq;
                    const bool full=k_row+Bc<=sk && (!p.causal || k_row+Bc-1<=first_diag) &&
                                    (p.window_left<0 || k_row>=last_diag-p.window_left) &&
                                    (p.window_right<0 || k_row+Bc-1<=first_diag+p.window_right) && p.softcap==0.f;
                    if (full) softmax_tile<T,false>(R_S,m,l,rescale,q_begin+r,k_row,c,sq,sk,p,scale_log2);
                    else softmax_tile<T,true>(R_S,m,l,rescale,q_begin+r,k_row,c,sq,sk,p,scale_log2);
                } else softmax_tile<T,false>(R_S,m,l,rescale,q_begin+r,k_row,c,sq,sk,p,scale_log2);
                rescale_o(R_O, rescale);
                uint32_t R_P[P_REGS<T>][4];
                pack_p<T>(R_S,R_P,lane_id);
                MBARRIER_WAIT(shared_address(&pipe.v_full[slot]), phase);
                if constexpr (ConsumerGroups == 2 && PingPong) {
                    if (p.pingpong) BAR_SYNC_WG(2 + consumer);
                }
                issue_pv<T>(R_O, R_P, (fp8 ? Vt_smem : V_smem) + slot * Bc * D);
                WGMMA_WAIT_GROUP(0);
                WGMMA_FENCE_ACC(R_O);
                if constexpr (ConsumerGroups == 2 && PingPong) {
                    if (p.pingpong && (consumer == 0 || i + 1 < count)) BAR_ARRIVE_WG(3 - consumer);
                }
                if (lane == 0) MBARRIER_ARRIVE(shared_address(&pipe.v_empty[slot]));
            }
#pragma unroll
            for (int row = 0; row < 2; ++row) {
                const int st_gmem_o_r = q_begin + r + row * 8;
                if (st_gmem_o_r < sq) {
                    const float norm = l[row] > 0 ? v_scale / l[row] : 0.f;
                    const float lse = l[row] > 0 ? (m[row] + log2f(l[row]) - p_offset) * kLn2 : -INFINITY;
#pragma unroll
                    for (int j = 0; j < D / 8; ++j) {
                        const int st_gmem_o_c = j * 8 + c, f = j * 4 + row * 2;
                        const float o0 = R_O[f] * norm, o1 = R_O[f+1] * norm;
                        if (p.splits > 1) {
                            float* st_gmem_o = p.partial + ((task.split * p.batch * p.heads + bh) * p.sq + st_gmem_o_r) * D + st_gmem_o_c;
                            *reinterpret_cast<float2*>(st_gmem_o) = make_float2(o0, o1);
                        } else {
                            const int seq_row = p.cu_q ? p.cu_q[b] + st_gmem_o_r : b * p.sq + st_gmem_o_r;
                            auto* st_gmem_o = static_cast<Output<T>*>(p.O) + (seq_row * p.heads + h) * D + st_gmem_o_c;
                            if constexpr (fp8) *reinterpret_cast<__nv_bfloat162*>(st_gmem_o) = __floats2bfloat162_rn(o0, o1);
                            else *reinterpret_cast<__half2*>(st_gmem_o) = __floats2half2_rn(o0, o1);
                        }
                    }
                    if (lane_id % 4 == 0) {
                        if (p.splits > 1) p.partial_lse[(task.split * p.batch * p.heads + bh) * p.sq + st_gmem_o_r] = lse;
                        else if (p.cu_q) p.LSE[h * p.total_q + p.cu_q[b] + st_gmem_o_r] = lse;
                        else p.LSE[bh * p.sq + st_gmem_o_r] = lse;
                    }
                }
            }
            CTA_SYNC<ConsumerGroups>();
            if constexpr (!Dynamic) { if (p.splits > 1) return; }
        }
    }

}

template <typename T>
__global__ void append_kv(const Params p) {
    constexpr int vector_elems = 16 / sizeof(T);
    constexpr int vectors_per_head = D / vector_elems;
    const int linear = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= p.batch * p.new_len * p.heads * vectors_per_head) return;
    const int token = linear / vectors_per_head / p.heads % p.new_len;
    const int h = linear / vectors_per_head % p.heads;
    const int b = linear / (p.new_len * p.heads * vectors_per_head);
    const int ld_gmem_k_r = token, ld_gmem_k_c = linear % vectors_per_head * vector_elems;
    const int st_gmem_k_r = p.used_k[b] + token, st_gmem_k_c = ld_gmem_k_c;
    if (st_gmem_k_r >= p.sk) return;
    int dst_batch = b, dst_row = st_gmem_k_r, dst_stride = p.sk;
    if (p.page_size) {
        dst_batch = p.page_table[b * p.pages_per_batch + st_gmem_k_r / p.page_size];
        dst_row = st_gmem_k_r % p.page_size;
        dst_stride = p.page_size;
    }
    const int source = ((b * p.new_len + ld_gmem_k_r) * p.heads + h) * D + ld_gmem_k_c;
    const int target = ((dst_batch * dst_stride + dst_row) * p.heads + h) * D + st_gmem_k_c;
    const int ld_gmem_v_r = ld_gmem_k_r, ld_gmem_v_c = ld_gmem_k_c;
    const int st_gmem_v_r = st_gmem_k_r, st_gmem_v_c = st_gmem_k_c;
    const auto* ld_gmem_k = reinterpret_cast<const uint4*>(static_cast<const T*>(p.Knew) + source);
    const auto* ld_gmem_v = reinterpret_cast<const uint4*>(static_cast<const T*>(p.Vnew) +
                           ((b * p.new_len + ld_gmem_v_r) * p.heads + h) * D + ld_gmem_v_c);
    auto* st_gmem_k = reinterpret_cast<uint4*>(const_cast<T*>(static_cast<const T*>(p.K)) + target);
    const int v_target_row = p.page_size ? st_gmem_v_r % p.page_size : st_gmem_v_r;
    auto* st_gmem_v = reinterpret_cast<uint4*>(const_cast<T*>(static_cast<const T*>(p.V)) +
                       ((dst_batch * dst_stride + v_target_row) * p.heads + h) * D + st_gmem_v_c);
    *st_gmem_k = *ld_gmem_k;
    *st_gmem_v = *ld_gmem_v;
}

// Small-M Decode: q1/page1 时一个 CTA 的同一 warpgroup 同时承担 cp.async 和 WGMMA。
// 直接 grid 划分 split，避免 producer WG 和 persistent task 的固定成本。
template <typename T>
__global__ void fa3_paged_smallm_kernel(const __grid_constant__ CUtensorMap q_map, const __grid_constant__ Params p) {
    constexpr bool fp8 = sizeof(T)==1;
    constexpr float p_offset = fp8?8.f:0.f;
    const int tid=threadIdx.x, h=blockIdx.y%p.heads, b=blockIdx.y/p.heads, split=blockIdx.x;
    const int r=(tid/32)*16+(tid%32)/4, c=(tid%4)*2, lane=tid%32;
    const int sk=p.used_k?p.used_k[b]:p.sk, tiles=(sk+Bc-1)/Bc;
    const int per_split=(tiles+p.splits-1)/p.splits, begin=split*per_split, end=min((split+1)*per_split,tiles);
    extern __shared__ __align__(1024) unsigned char shared[];
    T* Q_smem=reinterpret_cast<T*>(shared);
    T* K_smem=Q_smem+Br*D;
    T* V_smem=K_smem+2*Bc*D;
    T* Vt_smem=V_smem+2*Bc*D;
    __shared__ __align__(8) uint64_t q_full;
    const uint32_t q_bar=shared_address(&q_full);
    if(tid==0) {
        MBARRIER_INIT(q_bar);
        FENCE_PROXY_ASYNC_SHARED();
        MBARRIER_EXPECT_TX(q_bar,int(Br*D*sizeof(T)));
        load_tile<T,Br>(Q_smem,&q_map,0,h,b,q_bar);
    }
    __syncthreads();
    if(begin<end) load_paged_kv_cp_async<T,true,false>(K_smem,V_smem,p,begin*Bc,sk,b,h,tid);
    MBARRIER_WAIT(q_bar,0);
    float m[2]={-INFINITY,-INFINITY},l[2]={},R_O[64]={};
    float scale_log2=rsqrtf(float(D))*kLog2E, v_scale=1.f;
    const int bh=b*p.heads+h;
    if constexpr(fp8) {
        if(p.q_descale)scale_log2*=p.q_descale[bh];
        if(p.k_descale)scale_log2*=p.k_descale[bh];
        if(p.v_descale)v_scale=p.v_descale[bh];
    }
    for(int tile=begin;tile<end;++tile) {
        const int slot=(tile-begin)%2,next=slot^1;
        CP_ASYNC_WAIT();
        FENCE_PROXY_ASYNC_SHARED();
        __syncthreads();
        if(tile+1<end)
            load_paged_kv_cp_async<T,true,false>(K_smem+next*Bc*D,V_smem+next*Bc*D,p,(tile+1)*Bc,sk,b,h,tid);
        float R_S[64]={};
        issue_qk<T,Br>(R_S,Q_smem,K_smem+slot*Bc*D,0);
        if constexpr(fp8) {
            transpose_fp8_v(reinterpret_cast<const uint8_t*>(V_smem+slot*Bc*D),reinterpret_cast<uint8_t*>(Vt_smem),tid);
            FENCE_PROXY_ASYNC_SHARED();
        }
        WGMMA_WAIT_GROUP(0);
        WGMMA_FENCE_ACC(R_S);
        float rescale[2];
        if((tile+1)*Bc<=sk)
            softmax_tile<T,false>(R_S,m,l,rescale,r,tile*Bc,c,1,sk,p,scale_log2);
        else softmax_tile<T,true>(R_S,m,l,rescale,r,tile*Bc,c,1,sk,p,scale_log2);
        rescale_o(R_O,rescale);
        uint32_t R_P[P_REGS<T>][4];
        pack_p<T>(R_S,R_P,lane);
        if constexpr(fp8) __syncthreads();
        issue_pv<T>(R_O,R_P,fp8?Vt_smem:V_smem+slot*Bc*D);
        WGMMA_WAIT_GROUP(0);
        WGMMA_FENCE_ACC(R_O);
        __syncthreads();
    }
    if(r==0) {
        const float norm=l[0]>0?v_scale/l[0]:0.f;
#pragma unroll
        for(int j=0;j<D/8;++j) {
            const int st_gmem_o_r=0,st_gmem_o_c=j*8+c;
            float* st_gmem_o=p.partial+((split*p.batch*p.heads+bh)*p.sq+st_gmem_o_r)*D+st_gmem_o_c;
            *reinterpret_cast<float2*>(st_gmem_o)=make_float2(R_O[j*4]*norm,R_O[j*4+1]*norm);
        }
        if(c==0)p.partial_lse[(split*p.batch*p.heads+bh)*p.sq]=(l[0]>0?(m[0]+log2f(l[0])-p_offset)*kLn2:-INFINITY);
    }
}

template <typename Out>
__global__ void combine(const Params p) {
    const int row = blockIdx.x % p.sq, bh = blockIdx.x / p.sq;
    const int b = bh / p.heads, h = bh % p.heads;
    const int ld_gmem_o_r = row, ld_gmem_o_c = threadIdx.x;
    const int stride = p.batch * p.heads * p.sq;
    float m = -INFINITY;
    for (int s = 0; s < p.splits; ++s) m = fmaxf(m, p.partial_lse[s * stride + bh * p.sq + row]);
    float l = 0.f, R_O = 0.f;
    for (int s = 0; s < p.splits; ++s) {
        const float weight = isfinite(m) ? __expf(p.partial_lse[s * stride + bh * p.sq + row] - m) : 0.f;
        const float* ld_gmem_o = p.partial + (s * stride + bh * p.sq + ld_gmem_o_r) * D + ld_gmem_o_c;
        R_O += weight * ld_gmem_o[0];
        l += weight;
    }
    const int st_gmem_o_r = b * p.sq + row, st_gmem_o_c = threadIdx.x;
    auto* st_gmem_o = static_cast<Out*>(p.O) + (st_gmem_o_r * p.heads + h) * D + st_gmem_o_c;
    st_gmem_o[0] = Out(l > 0 ? R_O / l : 0.f);
    if (threadIdx.x == 0) p.LSE[bh * p.sq + row] = l > 0 ? m + logf(l) : -INFINITY;
}

template <typename T>
cudaError_t launch_smallm(const T* Q,const Params& p,cudaStream_t stream) {
    if(p.sq!=1||p.page_size!=1||p.splits<2||p.cu_q||p.cu_k||p.new_len||p.softcap>0||p.window_left>=0)
        return cudaErrorInvalidValue;
    alignas(64) CUtensorMap q_map{};
    if(make_map(q_map,Q,p.batch,p.heads,p.sq,Br)!=CUDA_SUCCESS)return cudaErrorInvalidValue;
    constexpr int bytes=(Br*D+4*Bc*D+(sizeof(T)==1?Bc*D:0))*sizeof(T);
    auto status=cudaFuncSetAttribute(fa3_paged_smallm_kernel<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(status!=cudaSuccess)return status;
    fa3_paged_smallm_kernel<T><<<dim3(p.splits,p.batch*p.heads),128,bytes,stream>>>(q_map,p);
    status=cudaGetLastError();
    if(status!=cudaSuccess)return status;
    combine<Output<T>><<<p.batch*p.heads,D,0,stream>>>(p);
    return cudaGetLastError();
}

template <typename T, int Groups, bool Dynamic, bool Mask, bool PingPong>
cudaError_t launch(const T* Q, const Params& p, int num_sm, cudaStream_t stream) {
    constexpr bool fp8 = sizeof(T) == 1;
    constexpr int TileM = Groups * Br;
    const int shared_bytes = (TileM * D + 4 * Bc * D + (fp8 && !p.v_colmajor ? 2 * Bc * D : 0)) * sizeof(T);
    alignas(64) CUtensorMap q_map{}, k_map{}, v_map{};
    const int q_batches = p.cu_q ? 1 : p.batch, q_seq = p.cu_q ? p.total_q : p.sq;
    const int k_batches = p.page_size ? p.num_pages : (p.cu_k ? 1 : p.batch);
    const int k_seq = p.page_size ? p.page_size : (p.cu_k ? p.total_k : p.sk);
    if (make_map(q_map, Q, q_batches, p.heads, q_seq, TileM) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (!(p.page_size && p.page_size % Bc != 0)) {
        if (make_map(k_map, static_cast<const T*>(p.K), k_batches, p.heads, k_seq, Bc) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
        if (p.v_colmajor) {
            uint64_t dims[]={uint64_t(p.sk),D,uint64_t(p.heads),uint64_t(p.batch)};
            uint64_t strides[]={uint64_t(p.sk),uint64_t(p.sk)*D,uint64_t(p.sk)*D*p.heads};
            uint32_t box[]={Bc,D,1,1},steps[]={1,1,1,1};
            if (cuTensorMapEncodeTiled(&v_map,CU_TENSOR_MAP_DATA_TYPE_UINT8,4,const_cast<void*>(p.V),
                                       dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,
                                       CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
        } else if (make_map(v_map, static_cast<const T*>(p.V), k_batches, p.heads, k_seq, Bc) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    cudaError_t status = cudaFuncSetAttribute(fa3_ws_kernel<T, Groups, Dynamic, Mask, PingPong>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (status != cudaSuccess) return status;
    if constexpr (Dynamic) prepare_tasks<<<1, 32, 0, stream>>>(p, TileM);
    const int max_tasks = p.batch * p.heads * ((p.sq + TileM - 1) / TileM) * p.splits;
    // Persistent static grid，varlen/paged 使用 compact metadata + 原子领取。
    const int blocks = (!Dynamic && p.splits > 1) ? max_tasks : std::min(max_tasks, num_sm);
    fa3_ws_kernel<T, Groups, Dynamic, Mask, PingPong><<<blocks, (Groups+1)*128, shared_bytes, stream>>>(q_map,k_map,v_map,p);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (p.splits > 1) combine<Output<T>><<<p.batch * p.heads * p.sq, D, 0, stream>>>(p);
    return cudaGetLastError();
}

template <typename T, int Groups, bool PingPong>
cudaError_t dispatch(const T* Q, const Params& p, int num_sm, cudaStream_t stream) {
    const bool dynamic = p.cu_q || p.cu_k || ((p.used_k || p.page_size) && p.splits == 1);
    const bool mask = p.causal || p.sk % Bc || dynamic || p.used_k || p.page_size || p.window_left >= 0 || p.window_right >= 0 || p.softcap > 0;
    if (dynamic) return launch<T, Groups, true, true, PingPong>(Q,p,num_sm,stream);
    if (mask) return launch<T, Groups, false, true, PingPong>(Q,p,num_sm,stream);
    return launch<T, Groups, false, false, PingPong>(Q,p,num_sm,stream);
}

template <typename T, bool PingPong>
cudaError_t run(const T* Q, const Params& p, int num_sm, cudaStream_t stream) {
    if (p.sq <= 0 || p.sk <= 0 || p.heads <= 0 || p.batch <= 0 || p.splits < 1 || num_sm <= 0 ||
        (p.splits > 1 && p.cu_q) || ((p.cu_q || p.cu_k || p.used_k || p.page_size) && !p.metadata))
        return cudaErrorInvalidValue;
    if (p.v_colmajor && (sizeof(T)!=1 || p.page_size || p.cu_q || p.cu_k || p.used_k || p.new_len>0 || p.sk%16))
        return cudaErrorInvalidValue;
    if (p.new_len > 0) {
        if (!p.used_k || !p.Knew || !p.Vnew || p.new_len > p.sk || p.cu_k) return cudaErrorInvalidValue;
        const int vectors = p.batch * p.new_len * p.heads * D * sizeof(T) / 16;
        append_kv<T><<<(vectors + 255) / 256, 256, 0, stream>>>(p);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    if (p.sq >= 128 && p.splits == 1)
        return dispatch<T, 2, PingPong>(Q,p,num_sm,stream);
    return dispatch<T, 1, PingPong>(Q,p,num_sm,stream);
}
} // namespace fa3_ws

extern "C" int run_fa3_ws(const void* Q, const fa3_ws::Params* params, int fp8, int num_sm, int pingpong_mode, cudaStream_t stream) {
    if (fp8) {
        if (pingpong_mode==2) return fa3_ws::launch_smallm<__nv_fp8_e4m3>(static_cast<const __nv_fp8_e4m3*>(Q),*params,stream);
        if (pingpong_mode) return fa3_ws::run<__nv_fp8_e4m3, true>(static_cast<const __nv_fp8_e4m3*>(Q), *params, num_sm, stream);
        return fa3_ws::run<__nv_fp8_e4m3, false>(static_cast<const __nv_fp8_e4m3*>(Q), *params, num_sm, stream);
    }
    if (pingpong_mode==2) return fa3_ws::launch_smallm<__half>(static_cast<const __half*>(Q),*params,stream);
    if (pingpong_mode) return fa3_ws::run<__half, true>(static_cast<const __half*>(Q), *params, num_sm, stream);
    return fa3_ws::run<__half, false>(static_cast<const __half*>(Q), *params, num_sm, stream);
}

#ifndef FA3_LIBRARY
#include "fa3_strategy_test_support.cuh"

namespace {
template <typename T>
void verify_ws(const char* name,int sq,int sk,bool ragged,int page,int splits,bool causal,int left=-1,int right=-1,
               float cap=0.f,int append=0,int pingpong=1,bool v_colmajor=false) {
    using namespace fa3_test;
    constexpr int B=2,H=2,D=128;
    using Out=fa3::Output<T>;
    uint32_t seed=917;
    const auto q=input<T>(B*sq*H*D,seed), k=input<T>(B*sk*H*D,seed),v=input<T>(B*sk*H*D,seed);
    const std::vector<int> qlens={sq,ragged?std::max(1,sq-13):sq};
    const std::vector<int> klens={sk,(ragged||page)?std::max(append+1,sk-7):sk};
    std::vector<T> qinput,kinput,vinput,knew,vnew;
    std::vector<int> cuq{0},cuk{0},used,table;
    for (int b=0;b<B;++b) {
        cuq.push_back(cuq.back()+qlens[b]);
        cuk.push_back(cuk.back()+klens[b]);
        used.push_back(klens[b]-append);
    }
    if (ragged) {
        for (int b=0;b<B;++b) {
            qinput.insert(qinput.end(),q.begin()+b*sq*H*D,q.begin()+(b*sq+qlens[b])*H*D);
            kinput.insert(kinput.end(),k.begin()+b*sk*H*D,k.begin()+(b*sk+klens[b])*H*D);
            vinput.insert(vinput.end(),v.begin()+b*sk*H*D,v.begin()+(b*sk+klens[b])*H*D);
        }
    } else { qinput=q;kinput=k;vinput=v; }
    if (append) {
        for (int b=0;b<B;++b) {
            const int first=(b*sk+used[b])*H*D, end=(b*sk+klens[b])*H*D;
            knew.insert(knew.end(),kinput.begin()+first,kinput.begin()+end);
            vnew.insert(vnew.end(),vinput.begin()+first,vinput.begin()+end);
            std::fill(kinput.begin()+first,kinput.begin()+end,T(0.f));
            std::fill(vinput.begin()+first,vinput.begin()+end,T(0.f));
        }
    }
    std::vector<T> kexpected,vexpected;
    const int pages_per_batch=page?(sk+page-1)/page:0,num_pages=B*pages_per_batch;
    if (page) {
        std::vector<T> paged_k(num_pages*page*H*D,T(0.f)),paged_v(paged_k.size(),T(0.f));
        kexpected=paged_k;vexpected=paged_v;
        for (int b=0;b<B;++b) {
            for(int p=0;p<pages_per_batch;++p) table.push_back(num_pages-1-(b*pages_per_batch+p));
            for(int row=0;row<sk;++row) {
                const int target=(table[b*pages_per_batch+row/page]*page+row%page)*H*D;
                const int source=(b*sk+row)*H*D;
                std::copy_n(kinput.begin()+source,H*D,paged_k.begin()+target);
                std::copy_n(vinput.begin()+source,H*D,paged_v.begin()+target);
                std::copy_n(k.begin()+source,H*D,kexpected.begin()+target);
                std::copy_n(v.begin()+source,H*D,vexpected.begin()+target);
            }
        }
        kinput=std::move(paged_k);vinput=std::move(paged_v);
    }
    if(v_colmajor) {
        for(int b=0;b<B;++b) for(int h=0;h<H;++h) for(int col=0;col<D;++col) for(int row=0;row<sk;++row)
            vinput[((b*H+h)*D+col)*sk+row]=v[((b*sk+row)*H+h)*D+col];
    }
    Buffer<T> Q(qinput),K(kinput),V(vinput),Knew(knew),Vnew(vnew);
    Buffer<Out> O(qinput.size());
    Buffer<float> LSE(ragged?cuq.back()*H:B*H*sq),partial(splits>1?splits*B*H*sq*D:0),
                  partial_lse(splits>1?splits*B*H*sq:0);
    Buffer<int> CUQ(ragged?cuq:std::vector<int>{}),CUK(ragged?cuk:std::vector<int>{}),
                Used((page||append)?used:std::vector<int>{}),Table(table),Metadata(B+2);
    fa3_ws::Params p{};
    p.K=K.ptr;p.V=V.ptr;p.O=O.ptr;p.LSE=LSE.ptr;p.partial=partial.ptr;p.partial_lse=partial_lse.ptr;
    p.cu_q=CUQ.ptr;p.cu_k=CUK.ptr;p.used_k=Used.ptr;p.page_table=Table.ptr;p.metadata=Metadata.ptr;
    p.batch=B;p.heads=H;p.sq=sq;p.sk=sk;p.total_q=cuq.back();p.total_k=cuk.back();
    p.page_size=page;p.num_pages=num_pages;p.pages_per_batch=pages_per_batch;p.splits=splits;p.causal=causal;
    p.window_left=left;p.window_right=right;p.softcap=cap;p.Knew=Knew.ptr;p.Vnew=Vnew.ptr;p.new_len=append;p.pingpong=1;p.v_colmajor=v_colmajor;
    cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    CUDA_CHECK(cudaError_t(run_fa3_ws(Q.ptr,&p,sizeof(T)==1,prop.multiProcessorCount,pingpong,nullptr)));
    CUDA_CHECK(cudaDeviceSynchronize());
    verify(name,q,k,v,O.read(),LSE.read(),B,H,D,sq,sk,qlens,klens,ragged,causal,left,right,cap);
    if (append) {
        const auto actual_k=K.read(),actual_v=V.read();
        const auto& ref_k=page?kexpected:k;const auto& ref_v=page?vexpected:v;
        assert(actual_k.size()==ref_k.size()&&actual_v.size()==ref_v.size());
        assert(std::memcmp(actual_k.data(),ref_k.data(),ref_k.size()*sizeof(T))==0);
        assert(std::memcmp(actual_v.data(),ref_v.data(),ref_v.size()*sizeof(T))==0);
    }
}
} // namespace

int main() {
    verify_ws<__half>("FP16 dense pingpong",256,512,false,0,1,false);
    verify_ws<__nv_fp8_e4m3>("FP8 dense pingpong",256,512,false,0,1,false);
    verify_ws<__half>("FP16 ragged causal",137,259,true,0,1,true);
    verify_ws<__nv_fp8_e4m3>("FP8 ragged causal",137,259,true,0,1,true);
    verify_ws<__half>("FP16 paged TMA split append",4,512,false,128,4,true,-1,0,0.f,4);
    verify_ws<__nv_fp8_e4m3>("FP8 paged gather split",1,512,false,1,4,true);
    verify_ws<__half>("FP16 smallM paged split",1,512,false,1,4,true,-1,0,0.f,0,2);
    verify_ws<__nv_fp8_e4m3>("FP8 smallM paged split",1,512,false,1,4,true,-1,0,0.f,0,2);
    verify_ws<__half>("FP16 local tail softcap",113,203,false,0,1,false,64,32,50.f);
    verify_ws<__nv_fp8_e4m3>("FP8 local tail softcap",113,203,false,0,1,false,64,32,50.f);
    verify_ws<__nv_fp8_e4m3>("FP8 V colmajor",128,192,false,0,1,false,-1,-1,0.f,0,true,true);
    verify_ws<__half>("FP16 all-masked causal rows",129,17,false,0,1,true);
}
#endif
