// Handbook: FA2 sparse: 读取 block/token 索引, 仅搬运选中的 K/V; QK/softmax/PV 和常规路径保持同样的 tile 数据流.
/******************************************************************************
 * Copyright (c) 2024, PAI, Alibaba Cloud.
 ******************************************************************************/

#pragma once

#include "flash_fwd_kernel.h"

namespace FLASH_NAMESPACE {

using namespace cute;

template <typename Kernel_traits,
          bool Is_dropout,
          bool Is_causal,
          bool Is_local,
          bool Has_alibi,
          bool Is_even_MN,
          bool Is_even_K,
          bool Is_softcap,
          bool Return_softmax,
          typename Params>
inline __device__ void sparse_attn_1rowblock(const Params &params, const int bidb, const int bidh, const int m_block) {
    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    // 共享内存.
    extern __shared__ char smem_[];

    // CTA 内线程编号.
    const int tidx = threadIdx.x;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kNWarps = Kernel_traits::kNWarps;

#ifndef FLASHATTENTION_DISABLE_DROPOUT
    auto seed_offset = at::cuda::philox::unpack(*reinterpret_cast<at::PhiloxCudaState const *>(params.philox_args));
#else
    auto seed_offset = std::make_tuple(uint64_t(0), uint64_t(0));
#endif
    flash::Dropout dropout(std::get<0>(seed_offset), std::get<1>(seed_offset), params.p_dropout_in_uint8_t, bidb, bidh, tidx, params.h);

    // Save seed and offset for backward, before any early exiting. Otherwise the 0-th thread block might
    // exit early and no one saves the rng states.
    if (Is_dropout && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && tidx == 0) {
        params.rng_state[0] = std::get<0>(seed_offset);
        params.rng_state[1] = std::get<1>(seed_offset);
    }

    const BlockInfo</*Varlen=*/!Is_even_MN> binfo(params, bidb);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;

    const int n_block_min =
        !Is_local ? 0 : std::max(0, (m_block * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q - params.window_size_left) / kBlockN);
    int n_block_max = cute::ceil_div(binfo.actual_seqlen_k, kBlockN);
    if (Is_causal || Is_local) {
        n_block_max =
            std::min(n_block_max,
                     cute::ceil_div((m_block + 1) * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q + params.window_size_right, kBlockN));
        // if (threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
        //     printf("m_block = %d, n_block_max = %d\n", m_block, n_block_max);
        // }
    }
    // We exit early and write 0 to gO and gLSE. This also covers the case where actual_seqlen_k == 0.
    // Otherwise we might read OOB elements from gK and gV.
    // if (tidx == 0) { printf("m_block = %d, n_block_min = %d, n_block_max = %d\n", m_block, n_block_min, n_block_max); }

    // We iterate over the blocks in reverse order. This is because the last block is the only one
    // that needs masking when we read K and V from global memory. Moreover, iterating in reverse
    // might save us 1 register (we just need n_block instead of both n_block and n_block_max).

    const index_t row_offset_p =
        ((bidb * params.h + bidh) * params.seqlen_q_rounded + m_block * kBlockM) * params.seqlen_k_rounded + (n_block_max - 1) * kBlockN;

    Tensor gmem_q =
        make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q_ptr) + binfo.q_offset(params.q_batch_stride, params.q_row_stride, bidb)),
                    make_shape(binfo.actual_seqlen_q, params.h, params.d),
                    make_stride(params.q_row_stride, params.q_head_stride, _1{}));
    Tensor gmem_q_tile = local_tile(gmem_q(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));  // (kBlockM, kHeadDim)
    Tensor gmem_k =
        make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr) + binfo.k_offset(params.k_batch_stride, params.k_row_stride, bidb)),
                    make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
                    make_stride(params.k_row_stride, params.k_head_stride, _1{}));
    Tensor gmem_k_tile =
        local_tile(gmem_k(_, bidh / params.h_h_k_ratio, _), Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));  // (kBlockN, kHeadDim, nblocksN)
    Tensor gmem_v =
        make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.v_ptr) + binfo.k_offset(params.v_batch_stride, params.v_row_stride, bidb)),
                    make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
                    make_stride(params.v_row_stride, params.v_head_stride, _1{}));
    Tensor gmem_v_tile =
        local_tile(gmem_v(_, bidh / params.h_h_k_ratio, _), Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));  // (kBlockN, kHeadDim, nblocksN)
    const index_t row_offset_k_token =
        binfo.k_offset(params.k_batch_stride, params.k_row_stride, bidb) + (bidh / params.h_h_k_ratio) * params.k_head_stride;
    const index_t row_offset_v_token =
        binfo.k_offset(params.v_batch_stride, params.v_row_stride, bidb) + (bidh / params.h_h_k_ratio) * params.v_head_stride;

    Tensor gKToken = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr) + row_offset_k_token),
                                 Shape<Int<kBlockN>, Int<kHeadDim>>{},
                                 make_stride(_0{}, _1{}));
    Tensor gVToken = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.v_ptr) + row_offset_v_token),
                                 Shape<Int<kBlockN>, Int<kHeadDim>>{},
                                 make_stride(_0{}, _1{}));

    Tensor gmem_p_tile = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.p_ptr) + row_offset_p),
                                     Shape<Int<kBlockM>, Int<kBlockN>>{},
                                     make_stride(params.seqlen_k_rounded, _1{}));

    Tensor smem_q_tile = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename Kernel_traits::SmemLayoutQ{});
    // Careful we're using the same smem for sQ and sK | sV if Share_Q_K_smem;
    Tensor smem_k_tile =
        make_tensor(smem_q_tile.data() + (Kernel_traits::Share_Q_K_smem ? 0 : size(smem_q_tile)), typename Kernel_traits::SmemLayoutKV{});
    Tensor smem_v_tile = make_tensor(smem_k_tile.data() + size(smem_k_tile), typename Kernel_traits::SmemLayoutKV{});
    Tensor smem_vt_tile = make_tensor(smem_v_tile.data(), typename Kernel_traits::SmemLayoutVtransposed{});
    Tensor smem_vt_no_swizzle = make_tensor(smem_v_tile.data().get(), typename Kernel_traits::SmemLayoutVtransposedNoSwizzle{});

    typename Kernel_traits::GmemTiledCopyQKV gmem_tiled_copy_QKV;
    auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);

    Tensor ld_gmem_q = gmem_thr_copy_QKV.partition_S(gmem_q_tile);
    Tensor st_smem_q = gmem_thr_copy_QKV.partition_D(smem_q_tile);
    Tensor ld_gmem_k = gmem_thr_copy_QKV.partition_S(gmem_k_tile);  // (KCPY, KCPY_N, KCPY_K, nblocksN)
    Tensor ld_gmem_k_block = ld_gmem_k(_, _, _, 0);
    auto ld_gmem_k_block_data = ld_gmem_k_block.data();
    Tensor ld_gmem_k_token = gmem_thr_copy_QKV.partition_S(gKToken);  // (KCPY, KCPY_N, KCPY_K)
    auto ld_gmem_k_token_data = ld_gmem_k_token.data();
    Tensor st_smem_k = gmem_thr_copy_QKV.partition_D(smem_k_tile);

    Tensor ld_gmem_v = gmem_thr_copy_QKV.partition_S(gmem_v_tile);  // (VCPY, VCPY_N, VCPY_K, nblocksN)
    Tensor ld_gmem_v_block = ld_gmem_v(_, _, _, 0);
    auto ld_gmem_v_block_data = ld_gmem_v_block.data();
    Tensor ld_gmem_v_token = gmem_thr_copy_QKV.partition_S(gVToken);  // (VCPY, VCPY_N, VCPY_K)
    auto ld_gmem_v_token_data = ld_gmem_v_token.data();
    Tensor st_smem_v = gmem_thr_copy_QKV.partition_D(smem_v_tile);

    typename Kernel_traits::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor R_Q = thr_mma.partition_fragment_A(smem_q_tile);          // (MMA,MMA_M,MMA_K)
    Tensor R_K = thr_mma.partition_fragment_B(smem_k_tile);          // (MMA,MMA_N,MMA_K)
    Tensor R_Vt = thr_mma.partition_fragment_B(smem_vt_no_swizzle);  // (MMA, MMA_K,MMA_N)

    Tensor st_gmem_s = thr_mma.partition_C(gmem_p_tile);

    Tensor R_O_acc = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});  // MMA, MMA_M, MMA_K

    //
    // 按 MMA fragment 重排 SMem copy atom.
    //

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    // if (cute::thread0()) {smem_thr_copy_Q.print_all();}
    Tensor ld_smem_q = smem_thr_copy_Q.partition_S(smem_q_tile);
    // if (cute::thread0()) {print(tSsQ.layout()); printf("\n");}

    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor ld_smem_k = smem_thr_copy_K.partition_S(smem_k_tile);

    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor ld_smem_vt = smem_thr_copy_V.partition_S(smem_vt_tile);

    //
    // 按逻辑坐标计算尾块有效性.
    //

    // 建立 Q/K tile 的逻辑坐标 tensor, 与实际 SMem layout 分开.
    Tensor cQ = make_identity_tensor(make_shape(size<0>(smem_q_tile), size<1>(smem_q_tile)));   // (BLK_M,BLK_K) -> (blk_m,blk_k)
    Tensor cKV = make_identity_tensor(make_shape(size<0>(smem_k_tile), size<1>(smem_k_tile)));  // (BLK_N,BLK_K) -> (blk_n,blk_k)
    // Tensor tScQ = thr_mma.partition_A(cQ);                           // (MMA,MMA_M,MMA_K)
    // if (cute::thread0()) {
    //     print(tScQ.layout()); printf("\n");
    //     for (int i = 0; i < size(tScQ); ++i) {
    //         printf("%d ", get<0>(tScQ(i)));
    //     }
    //     printf("\n");
    //     for (int i = 0; i < size(tScQ); ++i) {
    //         printf("%d ", get<1>(tScQ(i)));
    //     }
    //     printf("\n");
    // }

    // 以相同 thread slice 划分 identity tensor, 得到每个元素的逻辑坐标.
    Tensor ld_gmem_q_coord = gmem_thr_copy_QKV.partition_S(cQ);    // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    Tensor ld_gmem_kv_coord = gmem_thr_copy_QKV.partition_S(cKV);  // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)

    // Allocate predicate tensors for k
    Tensor ld_gmem_q_valid = make_tensor<bool>(make_shape(size<2>(st_smem_q)));
    Tensor ld_gmem_kv_valid = make_tensor<bool>(make_shape(size<2>(st_smem_k)));

    // 沿 head dim 计算列坐标并判断越界.
    if (!Is_even_K) {
#pragma unroll
        for (int k = 0; k < size(ld_gmem_q_valid); ++k) {
            const int ld_gmem_q_c = get<1>(ld_gmem_q_coord(0, 0, k));
            ld_gmem_q_valid(k) = ld_gmem_q_c < params.d;
        }
#pragma unroll
        for (int k = 0; k < size(ld_gmem_kv_valid); ++k) {
            const int ld_gmem_kv_c = get<1>(ld_gmem_kv_coord(0, 0, k));
            ld_gmem_kv_valid(k) = ld_gmem_kv_c < params.d;
        }
    }

    // 主循环预热: 先搬运初始 Q/K/V 分块.

    // We don't need to clear the sQ smem tiles since we'll only write out the valid outputs
    flash::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_QKV,
                                       ld_gmem_q,
                                       st_smem_q,
                                       ld_gmem_q_coord,
                                       ld_gmem_q_valid,
                                       binfo.actual_seqlen_q - m_block * kBlockM);
    cute::cp_async_fence();
    if (Kernel_traits::Is_Q_in_regs) {
        cute::cp_async_fence();
    }

    // // if (cute::thread(1, 0)) { print(tQsQ); }
    // // Tensor sQNoSwizzle = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename Kernel_traits::SmemLayoutQNoSwizzle{});
    // // if (cute::thread0()) { print(sQNoSwizzle); }

    if (Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<0>();
        __syncthreads();
        Tensor R_Q_copy_view = smem_thr_copy_Q.retile_D(R_Q);
        CUTE_STATIC_ASSERT_V(size<1>(ld_smem_q) == size<1>(R_Q_copy_view));  // M
        cute::copy(smem_tiled_copy_Q, ld_smem_q, R_Q_copy_view);
        __syncthreads();
    }

    int n_block = n_block_max - 1;
    // block_count: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M)]
    // block_offset: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M), NNZ_S]
    // num_blks = tl.load(block_count + off_hz * NUM_ROWS + start_m)
    // blks_ptr = block_offset + (off_hz * NUM_ROWS + start_m) * NNZ_S
    int num_blks = params.block_count[(bidb * params.h + bidh) * params.NUM_ROWS + m_block];
    auto *blks_ptr = params.block_offset + ((bidb * params.h + bidh) * params.NUM_ROWS + m_block) * params.NNZ_S;

    // if (threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.z < 2) { print(tKgK); }
    // __syncthreads();

    if (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem) {
        flash::cp_async_wait<1>();
        __syncthreads();
        Tensor R_Q_copy_view = smem_thr_copy_Q.retile_D(R_Q);
        CUTE_STATIC_ASSERT_V(size<1>(ld_smem_q) == size<1>(R_Q_copy_view));  // M
        cute::copy(smem_tiled_copy_Q, ld_smem_q, R_Q_copy_view);
    }

    clear(R_O_acc);

    flash::Softmax<2 * size<1>(R_O_acc)> softmax;

    const float alibi_slope =
        !Has_alibi || params.alibi_slopes_ptr == nullptr
            ? 0.0f
            : reinterpret_cast<float *>(params.alibi_slopes_ptr)[bidb * params.alibi_slopes_batch_stride + bidh] / params.scale_softmax;
    flash::Mask<Is_causal, Is_local, Has_alibi> mask(binfo.actual_seqlen_k,
                                                     binfo.actual_seqlen_q,
                                                     params.window_size_left,
                                                     params.window_size_right,
                                                     alibi_slope);

    // For performance reason, we separate out two kinds of iterations:
    // those that need masking on S, and those that don't.
    // We need masking on S for the very last block when K and V has length not multiple of kBlockN.
    // We also need masking on S if it's causal, for the last ceil_div(kBlockM, kBlockN) blocks.
    // We will have at least 1 "masking" iteration.

    // If not even_N, then seqlen_k might end in the middle of a block. In that case we need to
    // mask 2 blocks (e.g. when kBlockM == kBlockN), not just 1.
    constexpr int n_masking_steps =
        (!Is_causal && !Is_local) ? 1 : ((Is_even_MN && Is_causal) ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);
    // column_count: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M)]
    // column_index: torch.Tensor,  # [BATCH, N_HEADS, cdiv(N_CTX, BLOCK_SIZE_M), NNZ_V]
    // num_cols = tl.load(column_count + off_hz * NUM_ROWS + start_m)
    // cols_ptr = column_index + (off_hz * NUM_ROWS + start_m) * NNZ_V
    int num_cols = params.column_count[(bidb * params.h + bidh) * params.NUM_ROWS + m_block];
    int num_cols_block = (num_cols + kBlockN - 1) / kBlockN;
    if (num_blks <= 0 && num_cols_block <= 0) {
        Tensor gmem_o =
            make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.o_ptr) + binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb)),
                        make_shape(binfo.actual_seqlen_q, params.h, params.d),
                        make_stride(params.o_row_stride, params.o_head_stride, _1{}));
        Tensor gmem_o_tile = local_tile(gmem_o(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));  // (kBlockM, kHeadDim)

        Tensor gmem_lse_tile = get_lse_tile<ElementAccum, Params, kBlockM, Is_even_MN>(params, bidb, bidh, m_block, binfo);

        typename Kernel_traits::GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
        Tensor st_gmem_o = gmem_thr_copy_O.partition_D(gmem_o_tile);
        Tensor R_O = make_tensor<Element>(shape(st_gmem_o));
        clear(R_O);
        // Construct identity layout for sO
        Tensor cO = make_identity_tensor(make_shape(size<0>(gmem_o_tile), size<1>(gmem_o_tile)));  // (BLK_M,BLK_K) -> (blk_m,blk_k)
        // 以相同 thread slice 划分 identity tensor, 得到每个元素的逻辑坐标.
        Tensor st_gmem_o_coord = gmem_thr_copy_O.partition_D(cO);
        Tensor st_gmem_o_valid = make_tensor<bool>(make_shape(size<2>(st_gmem_o)));
        if (!Is_even_K) {
#pragma unroll
            for (int k = 0; k < size(st_gmem_o_valid); ++k) {
                st_gmem_o_valid(k) = get<1>(st_gmem_o_coord(0, 0, k)) < params.d;
            }
        }
        // Clear_OOB_K must be false since we don't want to write zeros to gmem
        flash::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(gmem_tiled_copy_O,
                                                                                          R_O,
                                                                                          st_gmem_o,
                                                                                          st_gmem_o_coord,
                                                                                          st_gmem_o_valid,
                                                                                          binfo.actual_seqlen_q - m_block * kBlockM);
#pragma unroll
        for (int m = 0; m < size<1>(st_gmem_o); ++m) {
            const int st_gmem_o_r = get<0>(st_gmem_o_coord(0, m, 0));
            const int st_gmem_o_c = get<1>(st_gmem_o_coord(0, m, 0));
            if (st_gmem_o_r < binfo.actual_seqlen_q - m_block * kBlockM && st_gmem_o_c == 0) {
                gmem_lse_tile(st_gmem_o_r) = INFINITY;
            }
        }
        return;
    }
    if (num_blks > 0) {
        int block_index = num_blks - 1;
        // We don't need to clear the sK smem tiles since we'll mask out the scores anyway.
        ld_gmem_k_block.data() = ld_gmem_k_block_data + blks_ptr[block_index] * int64_t(params.k_row_stride);
        flash::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_QKV,
                                           ld_gmem_k_block,
                                           st_smem_k,
                                           ld_gmem_kv_coord,
                                           ld_gmem_kv_valid,
                                           binfo.actual_seqlen_k - blks_ptr[block_index]);
        cute::cp_async_fence();
        for (int n = 0; n < n_masking_steps && block_index >= 0; ++n, --block_index) {
            int start_n = blks_ptr[block_index];  // replace n_block * kBlockN

            Tensor R_S_acc = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
            clear(R_S_acc);
            flash::cp_async_wait<0>();
            __syncthreads();

            // Advance gV
            ld_gmem_v_block.data() = ld_gmem_v_block_data + start_n * int64_t(params.v_row_stride);
            if (block_index < num_blks - 1) {
                flash::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, ld_gmem_v_block, st_smem_v, ld_gmem_kv_coord, ld_gmem_kv_valid);
            } else {
                // Clear the smem tiles to account for predicated off loads
                flash::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/true>(gmem_tiled_copy_QKV,
                                                                          ld_gmem_v_block,
                                                                          st_smem_v,
                                                                          ld_gmem_kv_coord,
                                                                          ld_gmem_kv_valid,
                                                                          binfo.actual_seqlen_k - start_n);
            }
            cute::cp_async_fence();

            flash::gemm</*A_in_regs=*/Kernel_traits::Is_Q_in_regs>(R_S_acc,
                                                                   R_Q,
                                                                   R_K,
                                                                   ld_smem_q,
                                                                   ld_smem_k,
                                                                   tiled_mma,
                                                                   smem_tiled_copy_Q,
                                                                   smem_tiled_copy_K,
                                                                   smem_thr_copy_Q,
                                                                   smem_thr_copy_K);
            // if (cute::thread0()) { print(acc_s); }
            if constexpr (Is_softcap) {
                flash::apply_softcap(R_S_acc, params.softcap);
            }

            mask.template apply_mask<Is_causal, Is_even_MN>(R_S_acc, start_n, m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4, kNWarps * 16);

            flash::cp_async_wait<0>();
            __syncthreads();
            if (block_index > 0) {
                ld_gmem_k_block.data() = ld_gmem_k_block_data + blks_ptr[block_index - 1] * int64_t(params.k_row_stride);
                flash::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, ld_gmem_k_block, st_smem_k, ld_gmem_kv_coord, ld_gmem_kv_valid);
                // This cp_async_fence needs to be in the if block, otherwise the synchronization
                // isn't right and we get race conditions.
                cute::cp_async_fence();
            }

            // TODO: when we have key_padding_mask we'll need to Check_inf
            n == 0 ? softmax.template softmax_rescale_o</*Is_first=*/true, /*Check_inf=*/Is_causal || Is_local>(R_S_acc,
                                                                                                                R_O_acc,
                                                                                                                params.scale_softmax_log2)
                   : softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/Is_causal || Is_local>(R_S_acc,
                                                                                                                 R_O_acc,
                                                                                                                 params.scale_softmax_log2);

            // Convert acc_s from fp32 to fp16/bf16
            Tensor rP = flash::convert_type<Element>(R_S_acc);
            int block_row_idx = m_block * (kBlockM / 16) + tidx / 32;
            int block_col_idx = n_block * (kBlockN / 32);
            if (Return_softmax) {
                Tensor rP_drop = make_fragment_like(rP);
                cute::copy(rP, rP_drop);
                dropout.template apply_dropout</*encode_dropout_in_sign_bit=*/true>(rP_drop, block_row_idx, block_col_idx, kNWarps);
                cute::copy(rP_drop, st_gmem_s);
                st_gmem_s.data() = st_gmem_s.data() + (-kBlockN);
            }
            if (Is_dropout) {
                dropout.apply_dropout(rP, block_row_idx, block_col_idx, kNWarps);
            }

            // Reshape rP from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
            // if using m16n8k16 or (4, MMA_M, MMA_N) if using m16n8k8.
            Tensor R_P = make_tensor(rP.data(), flash::convert_layout_acc_Aregs<Kernel_traits::TiledMma>(rP.layout()));
            // if (cute::thread0()) { print(tOrP); }
            flash::gemm_rs(R_O_acc, R_P, R_Vt, ld_smem_vt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
            // if (cute::thread0()) { print(scores); }
        }
        for (; block_index >= 0; --block_index) {
            int start_n = blks_ptr[block_index];  // replace n_block * kBlockN

            Tensor R_S_acc = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
            clear(R_S_acc);
            flash::cp_async_wait<0>();
            __syncthreads();

            // Advance gV
            ld_gmem_v_block.data() = ld_gmem_v_block_data + start_n * int64_t(params.v_row_stride);
            flash::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, ld_gmem_v_block, st_smem_v, ld_gmem_kv_coord, ld_gmem_kv_valid);

            cute::cp_async_fence();

            flash::gemm</*A_in_regs=*/Kernel_traits::Is_Q_in_regs>(R_S_acc,
                                                                   R_Q,
                                                                   R_K,
                                                                   ld_smem_q,
                                                                   ld_smem_k,
                                                                   tiled_mma,
                                                                   smem_tiled_copy_Q,
                                                                   smem_tiled_copy_K,
                                                                   smem_thr_copy_Q,
                                                                   smem_thr_copy_K);
            // if (cute::thread0()) { print(acc_s); }
            if constexpr (Is_softcap) {
                flash::apply_softcap(R_S_acc, params.softcap);
            }

            flash::cp_async_wait<0>();
            __syncthreads();
            if (block_index > 0) {
                ld_gmem_k_block.data() = ld_gmem_k_block_data + blks_ptr[block_index - 1] * int64_t(params.k_row_stride);
                flash::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, ld_gmem_k_block, st_smem_k, ld_gmem_kv_coord, ld_gmem_kv_valid);
                // This cp_async_fence needs to be in the if block, otherwise the synchronization
                // isn't right and we get race conditions.
                cute::cp_async_fence();
            }

            softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/Is_causal || Is_local>(R_S_acc, R_O_acc, params.scale_softmax_log2);

            // Convert acc_s from fp32 to fp16/bf16
            Tensor rP = flash::convert_type<Element>(R_S_acc);
            int block_row_idx = m_block * (kBlockM / 16) + tidx / 32;
            int block_col_idx = n_block * (kBlockN / 32);
            if (Return_softmax) {
                Tensor rP_drop = make_fragment_like(rP);
                cute::copy(rP, rP_drop);
                dropout.template apply_dropout</*encode_dropout_in_sign_bit=*/true>(rP_drop, block_row_idx, block_col_idx, kNWarps);
                cute::copy(rP_drop, st_gmem_s);
                st_gmem_s.data() = st_gmem_s.data() + (-kBlockN);
            }
            if (Is_dropout) {
                dropout.apply_dropout(rP, block_row_idx, block_col_idx, kNWarps);
            }

            // Reshape rP from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
            // if using m16n8k16 or (4, MMA_M, MMA_N) if using m16n8k8.
            Tensor R_P = make_tensor(rP.data(), flash::convert_layout_acc_Aregs<Kernel_traits::TiledMma>(rP.layout()));
            // if (cute::thread0()) { print(tOrP); }
            flash::gemm_rs(R_O_acc, R_P, R_Vt, ld_smem_vt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
            // if (cute::thread0()) { print(scores); }
        }
    }

    if (num_cols > 0) {
        auto *cols_ptr = params.column_index + ((bidb * params.h + bidh) * params.NUM_ROWS + m_block) * params.NNZ_V;
// We don't need to clear the sK smem tiles since we'll mask out the scores anyway.
#pragma unroll
        for (int m = 0; m < size<1>(ld_gmem_k_token); ++m) {
            if (Is_even_MN || get<0>(ld_gmem_kv_coord(0, m, 0)) < num_cols) {  // Is_even_MN
                ld_gmem_k_token.data() = ld_gmem_k_token_data + cols_ptr[get<0>(ld_gmem_kv_coord(0, m, 0))] * int64_t(params.k_row_stride);
#pragma unroll
                for (int k = 0; k < size<2>(ld_gmem_k_token); ++k) {
                    if (Is_even_K || ld_gmem_kv_valid(k)) {
                        cute::copy(gmem_tiled_copy_QKV, ld_gmem_k_token(_, m, k), st_smem_k(_, m, k));
                    } else {  // Clear_OOB_K
                        cute::clear(st_smem_k(_, m, k));
                    }
                }
            }
        }
        cute::cp_async_fence();
        for (int n = 0; n < num_cols_block; ++n) {
            // cols = tl.load(cols_ptr + start_n + offs_n, mask=n_mask, other=0)
            // int start_n = cols_ptr[n * kBlockN];  // replace n_block * kBlockN

            Tensor R_S_acc = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
            clear(R_S_acc);
            flash::cp_async_wait<0>();
            __syncthreads();

            // Advance gV
            if (n < num_cols_block - 1) {
#pragma unroll
                for (int m = 0; m < size<1>(ld_gmem_v_token); ++m) {
                    ld_gmem_v_token.data() =
                        ld_gmem_v_token_data + cols_ptr[n * kBlockN + get<0>(ld_gmem_kv_coord(0, m, 0))] * int64_t(params.v_row_stride);
#pragma unroll
                    for (int k = 0; k < size<2>(ld_gmem_v_token); ++k) {
                        if (Is_even_K || ld_gmem_kv_valid(k)) {
                            cute::copy(gmem_tiled_copy_QKV, ld_gmem_v_token(_, m, k), st_smem_v(_, m, k));
                        } else {  // Clear_OOB_K
                            cute::clear(st_smem_v(_, m, k));
                        }
                    }
                }
            } else {
// Clear the smem tiles to account for predicated off loads
#pragma unroll
                for (int m = 0; m < size<1>(ld_gmem_v_token); ++m) {
                    if (Is_even_MN || n * kBlockN + get<0>(ld_gmem_kv_coord(0, m, 0)) < num_cols) {  // Is_even_MN
                        ld_gmem_v_token.data() =
                            ld_gmem_v_token_data + cols_ptr[n * kBlockN + get<0>(ld_gmem_kv_coord(0, m, 0))] * int64_t(params.v_row_stride);
#pragma unroll
                        for (int k = 0; k < size<2>(ld_gmem_v_token); ++k) {
                            if (Is_even_K || ld_gmem_kv_valid(k)) {
                                cute::copy(gmem_tiled_copy_QKV, ld_gmem_v_token(_, m, k), st_smem_v(_, m, k));
                            } else {  // Clear_OOB_K
                                cute::clear(st_smem_v(_, m, k));
                            }
                        }
                    } else {  // Clear_OOB_MN
                        cute::clear(st_smem_v(_, m, _));
                    }
                }
            }
            cute::cp_async_fence();

            flash::gemm</*A_in_regs=*/Kernel_traits::Is_Q_in_regs>(R_S_acc,
                                                                   R_Q,
                                                                   R_K,
                                                                   ld_smem_q,
                                                                   ld_smem_k,
                                                                   tiled_mma,
                                                                   smem_tiled_copy_Q,
                                                                   smem_tiled_copy_K,
                                                                   smem_thr_copy_Q,
                                                                   smem_thr_copy_K);
            // if (cute::thread0()) { print(acc_s); }
            if constexpr (Is_softcap) {
                flash::apply_softcap(R_S_acc, params.softcap);
            }

            if (n >= num_cols_block - n_masking_steps) {
                Tensor tensor = make_tensor(R_S_acc.data(), flash::convert_layout_acc_rowcol(R_S_acc.layout()));
                const int lane_id = threadIdx.x % 32;
                const int col_idx_offset = n * kBlockN + (lane_id % 4) * 2;
                const int row_idx_offset = m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4;
                const int warp_row_stride = kNWarps * 16;
                const int max_seqlen_k = binfo.actual_seqlen_k;
                const int max_seqlen_q = binfo.actual_seqlen_q;
#pragma unroll
                for (int mi = 0; mi < size<0, 1>(tensor); ++mi) {
                    const int row_idx_base = row_idx_offset + mi * warp_row_stride;
#pragma unroll
                    for (int i = 0; i < size<0, 0>(tensor); ++i) {
                        const int row_idx = row_idx_base + i * 8;
                        const int col_idx_limit = Is_causal ? std::min(max_seqlen_k, row_idx + 1 + max_seqlen_k - max_seqlen_q) : max_seqlen_k;
#pragma unroll
                        for (int nj = 0; nj < size<1, 1>(tensor); ++nj) {
                            const int col_idx_base = col_idx_offset + nj * 8;
#pragma unroll
                            for (int j = 0; j < size<1, 0>(tensor); ++j) {
                                if (col_idx_base + j >= num_cols || cols_ptr[col_idx_base + j] >= col_idx_limit) {
                                    tensor(make_coord(i, mi), make_coord(j, nj)) = -INFINITY;
                                }
                            }
                        }
                    }
                }
            }

            flash::cp_async_wait<0>();
            __syncthreads();
            if (n < num_cols_block - 2) {
#pragma unroll
                for (int m = 0; m < size<1>(ld_gmem_k_token); ++m) {
                    int token_idx = cols_ptr[(n + 1) * kBlockN + get<0>(ld_gmem_kv_coord(0, m, 0))];
                    ld_gmem_k_token.data() = ld_gmem_k_token_data + token_idx * int64_t(params.k_row_stride);
#pragma unroll
                    for (int k = 0; k < size<2>(ld_gmem_k_token); ++k) {
                        if (Is_even_K || ld_gmem_kv_valid(k)) {
                            cute::copy(gmem_tiled_copy_QKV, ld_gmem_k_token(_, m, k), st_smem_k(_, m, k));
                        } else {  // Clear_OOB_K
                            cute::clear(st_smem_k(_, m, k));
                        }
                    }
                }
                // This cp_async_fence needs to be in the if block, otherwise the synchronization
                // isn't right and we get race conditions.
                cute::cp_async_fence();
            } else if (n == num_cols_block - 2) {
#pragma unroll
                for (int m = 0; m < size<1>(ld_gmem_k_token); ++m) {
                    if (Is_even_MN || (n + 1) * kBlockN + get<0>(ld_gmem_kv_coord(0, m, 0)) < num_cols) {  // Is_even_MN
                        int token_idx = cols_ptr[(n + 1) * kBlockN + get<0>(ld_gmem_kv_coord(0, m, 0))];
                        ld_gmem_k_token.data() = ld_gmem_k_token_data + token_idx * int64_t(params.k_row_stride);
#pragma unroll
                        for (int k = 0; k < size<2>(ld_gmem_k_token); ++k) {
                            if (Is_even_K || ld_gmem_kv_valid(k)) {
                                cute::copy(gmem_tiled_copy_QKV, ld_gmem_k_token(_, m, k), st_smem_k(_, m, k));
                            } else {  // Clear_OOB_K
                                cute::clear(st_smem_k(_, m, k));
                            }
                        }
                    }
                }
                cute::cp_async_fence();
            }

            // TODO: when we have key_padding_mask we'll need to Check_inf
            (num_blks <= 0 && n == 0)
                ? softmax.template softmax_rescale_o</*Is_first=*/true, /*Check_inf=*/Is_causal || Is_local>(R_S_acc,
                                                                                                             R_O_acc,
                                                                                                             params.scale_softmax_log2)
                : softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/Is_causal || Is_local>(R_S_acc,
                                                                                                              R_O_acc,
                                                                                                              params.scale_softmax_log2);

            // Convert acc_s from fp32 to fp16/bf16
            Tensor rP = flash::convert_type<Element>(R_S_acc);
            int block_row_idx = m_block * (kBlockM / 16) + tidx / 32;
            int block_col_idx = n_block * (kBlockN / 32);
            if (Return_softmax) {
                Tensor rP_drop = make_fragment_like(rP);
                cute::copy(rP, rP_drop);
                dropout.template apply_dropout</*encode_dropout_in_sign_bit=*/true>(rP_drop, block_row_idx, block_col_idx, kNWarps);
                cute::copy(rP_drop, st_gmem_s);
                st_gmem_s.data() = st_gmem_s.data() + (-kBlockN);
            }
            if (Is_dropout) {
                dropout.apply_dropout(rP, block_row_idx, block_col_idx, kNWarps);
            }

            // Reshape rP from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
            // if using m16n8k16 or (4, MMA_M, MMA_N) if using m16n8k8.
            Tensor R_P = make_tensor(rP.data(), flash::convert_layout_acc_Aregs<Kernel_traits::TiledMma>(rP.layout()));
            // if (cute::thread0()) { print(tOrP); }
            flash::gemm_rs(R_O_acc, R_P, R_Vt, ld_smem_vt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
            // if (cute::thread0()) { print(scores); }
        }
    }

    // Epilogue

    Tensor lse = softmax.template normalize_softmax_lse<Is_dropout>(R_O_acc, params.scale_softmax, params.rp_dropout);

    // Convert acc_o from fp32 to fp16/bf16
    Tensor rO = flash::convert_type<Element>(R_O_acc);
    Tensor smem_o_tile = make_tensor(smem_q_tile.data(), typename Kernel_traits::SmemLayoutO{});  // (SMEM_M,SMEM_N)
    // Partition sO to match the accumulator partitioning
    auto smem_tiled_copy_O = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomO{}, tiled_mma);
    auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
    Tensor taccOrO = smem_thr_copy_O.retile_S(rO);              // ((Atom,AtomNum), MMA_M, MMA_N)
    Tensor taccOsO = smem_thr_copy_O.partition_D(smem_o_tile);  // ((Atom,AtomNum),PIPE_M,PIPE_N)

    // sO has the same size as sQ, so we don't need to sync here.
    if (Kernel_traits::Share_Q_K_smem) {
        __syncthreads();
    }

    cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);

    Tensor gmem_o =
        make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.o_ptr) + binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb)),
                    make_shape(binfo.actual_seqlen_q, params.h, params.d),
                    make_stride(params.o_row_stride, params.o_head_stride, _1{}));
    Tensor gmem_o_tile = local_tile(gmem_o(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));  // (kBlockM, kHeadDim)
    Tensor gmem_lse_tile = get_lse_tile<ElementAccum, Params, kBlockM, Is_even_MN>(params, bidb, bidh, m_block, binfo);

    typename Kernel_traits::GmemTiledCopyO gmem_tiled_copy_O;
    auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
    Tensor smem_o_copy = gmem_thr_copy_O.partition_S(smem_o_tile);  // ((Atom,AtomNum),ATOM_M,ATOM_N)
    Tensor st_gmem_o = gmem_thr_copy_O.partition_D(gmem_o_tile);

    __syncthreads();

    Tensor R_O = make_tensor<Element>(shape(st_gmem_o));
    cute::copy(gmem_tiled_copy_O, smem_o_copy, R_O);

    Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});  // (BLK_M,BLK_K) -> (blk_m,blk_k)
    Tensor taccOcO = thr_mma.partition_C(caccO);                                // (MMA,MMA_M,MMA_K)
    static_assert(decltype(size<0>(taccOcO))::value == 4);
    // Convert to ((2, 2), MMA_M, MMA_K) then take only the row indices.
    Tensor taccOcO_row = logical_divide(taccOcO, Shape<_2>{})(make_coord(0, _), _, 0);
    CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_row));  // MMA_M
    if (get<1>(taccOcO_row(0)) == 0) {
#pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            const int row = get<0>(taccOcO_row(mi));
            if (row < binfo.actual_seqlen_q - m_block * kBlockM) {
                gmem_lse_tile(row) = lse(mi);
            }
        }
    }

    // Construct identity layout for sO
    Tensor cO = make_identity_tensor(make_shape(size<0>(smem_o_tile), size<1>(smem_o_tile)));  // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // 以相同 thread slice 划分 identity tensor, 得到每个元素的逻辑坐标.
    Tensor st_gmem_o_coord = gmem_thr_copy_O.partition_D(cO);  // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    Tensor st_gmem_o_valid = make_tensor<bool>(make_shape(size<2>(st_gmem_o)));
    if (!Is_even_K) {
#pragma unroll
        for (int k = 0; k < size(st_gmem_o_valid); ++k) {
            st_gmem_o_valid(k) = get<1>(st_gmem_o_coord(0, 0, k)) < params.d;
        }
    }
    // Clear_OOB_K must be false since we don't want to write zeros to gmem
    flash::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(gmem_tiled_copy_O,
                                                                                      R_O,
                                                                                      st_gmem_o,
                                                                                      st_gmem_o_coord,
                                                                                      st_gmem_o_valid,
                                                                                      binfo.actual_seqlen_q - m_block * kBlockM);
}

template <typename Kernel_traits,
          bool Is_dropout,
          bool Is_causal,
          bool Is_local,
          bool Has_alibi,
          bool Is_even_MN,
          bool Is_even_K,
          bool Is_softcap,
          bool Return_softmax,
          typename Params>
inline __device__ void compute_sparse_attn(const Params &params) {
    const int m_block = blockIdx.x;
    // The block index for the batch.
    const int bidb = blockIdx.y;
    // The block index for the head.
    const int bidh = blockIdx.z;

    // We want the fwd and bwd to generate the same dropout pattern (RNG), without restricting
    // them to have the same number of threads or have to traverse the attention matrix
    // in the same order.
    // In the Philox RNG, we use the offset to store the batch, head, and the lane id
    // (within a warp). We use the subsequence to store the location of the 16 x 32 blocks within
    // the attention matrix. This way, as long as we have the batch, head, and the location of
    // the 16 x 32 block within the attention matrix, we can generate the exact same dropout pattern.

    flash::sparse_attn_1rowblock<Kernel_traits, Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax>(
        params,
        bidb,
        bidh,
        m_block);
}

}  // namespace FLASH_NAMESPACE