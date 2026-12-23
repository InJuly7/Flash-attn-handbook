// Standalone CUDA launch adapter. It calls the pinned upstream run_mha_fwd_<...>
// entrypoint, leaving the kernel selection inside the original launch templates.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <type_traits>
#include <cutlass/numeric_types.h>
#include "flash.h"
#if TEST_SPARSE
#include "flash_sparse.h"
#endif

#if FA_VERSION == 2
using namespace FLASH_NAMESPACE;
#endif

#if TEST_DTYPE == 0
using Element = cutlass::half_t;
#elif TEST_DTYPE == 1
using Element = cutlass::bfloat16_t;
#else
using Element = cutlass::float_e4m3_t;
#endif
using ElementOut = std::conditional_t<TEST_DTYPE == 2, cutlass::bfloat16_t, Element>;

struct FwdArgs {
    void *q, *k, *v, *o, *lse, *o_partial, *lse_partial, *stream;
    int *cu_q, *cu_k, *used_k, *page_table, *metadata;
    float *q_descale, *k_descale, *v_descale;
    int b, sq, sk, h, hk, d, dv, d_rounded, dv_rounded, total_q, total_k;
    int causal, local, window_left, window_right, splits, page_size, num_pages, pages_per_batch;
    int num_sm, varlen, v_colmajor;
    float scale, softcap;
    int64_t q_batch, q_row, q_head;
    int64_t k_batch, k_row, k_head;
    int64_t v_batch, v_row, v_head, v_dim;
    int64_t o_batch, o_row, o_head;
    const int *block_count, *block_offset, *column_count, *column_index;
    int sparse_num_rows, sparse_nnz_s, sparse_nnz_v;
    void *k_new, *v_new;
    int new_len;
    int64_t knew_batch, knew_row, knew_head, vnew_batch, vnew_row, vnew_head;
};

extern "C" int run_forward(FwdArgs const *a) {
    try {
#if TEST_SPARSE
        Flash_fwd_params_sparse p{};
        p.block_count = a->block_count;
        p.block_offset = a->block_offset;
        p.column_count = a->column_count;
        p.column_index = a->column_index;
        p.NUM_ROWS = a->sparse_num_rows;
        p.NNZ_S = a->sparse_nnz_s;
        p.NNZ_V = a->sparse_nnz_v;
#else
        Flash_fwd_params p{};
#endif
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(a->stream);
        p.q_ptr = a->q;
        p.k_ptr = a->k;
        p.v_ptr = a->v;
        p.o_ptr = a->o;
        p.softmax_lse_ptr = a->lse;
        p.q_batch_stride = a->q_batch;
        p.q_row_stride = a->q_row;
        p.q_head_stride = a->q_head;
        p.k_batch_stride = a->k_batch;
        p.k_row_stride = a->k_row;
        p.k_head_stride = a->k_head;
        p.v_batch_stride = a->v_batch;
        p.v_row_stride = a->v_row;
        p.v_head_stride = a->v_head;
        p.o_batch_stride = a->o_batch;
        p.o_row_stride = a->o_row;
        p.o_head_stride = a->o_head;
        p.b = a->b;
        p.h = a->h;
        p.h_k = a->hk;
        p.seqlen_q = a->sq;
        p.seqlen_k = a->sk;
        p.seqlen_q_rounded = (a->sq + 127) / 128 * 128;
        p.seqlen_k_rounded = (a->sk + 127) / 128 * 128;
        p.d = a->d;
        p.d_rounded = a->d_rounded;
        p.cu_seqlens_q = a->cu_q;
        p.cu_seqlens_k = a->cu_k;
        p.seqused_k = a->used_k;
        p.p_dropout = 1.f;
        p.p_dropout_in_uint8_t = 255;
        p.rp_dropout = 1.f;
        p.is_bf16 = TEST_DTYPE == 1;
        p.is_causal = a->causal;
        p.window_size_left = a->window_left;
        p.window_size_right = a->window_right;
        p.num_splits = a->splits;
        p.oaccum_ptr = a->o_partial;
        p.softmax_lseaccum_ptr = a->lse_partial;
#if FA_VERSION == 2
        // FA2 cache uses the compiled round-up bucket and FP32 partial O/LSE.
        p.h_h_k_ratio = a->h / a->hk;
        p.total_q = a->total_q;
        p.is_seqlens_k_cumulative = true;
        p.unpadded_lse = a->cu_q != nullptr;
        p.block_table = a->page_table;
        p.block_table_batch_stride = a->pages_per_batch;
        p.page_block_size = a->page_size;
        p.scale_softmax = a->softcap > 0 ? a->softcap : a->scale;
        p.softcap = a->softcap > 0 ? a->scale / a->softcap : 0.f;
        p.scale_softmax_log2 = p.scale_softmax * 1.4426950408889634f;
        p.scale_softmax_rp_dropout = p.scale_softmax;
        if (p.window_size_left < 0 && p.window_size_right >= 0) p.window_size_left = p.seqlen_k;
        if (p.window_size_left >= 0 && p.window_size_right < 0) p.window_size_right = p.seqlen_k;
#if TEST_SPARSE
        run_mha_fwd_sparse_<Element, TEST_DIM, TEST_CAUSAL>(p, stream);
#elif TEST_SPLIT
        run_mha_fwd_splitkv_dispatch<Element, TEST_DIM, TEST_CAUSAL>(p, stream);
#else
        run_mha_fwd_<Element, TEST_DIM, TEST_CAUSAL>(p, stream);
#endif
#else
        p.v_dim_stride = a->v_dim;
        p.total_q = a->total_q;
        p.total_k = a->total_k;
        p.b_k = a->b;
        p.dv = a->dv;
        p.dv_rounded = a->dv_rounded;
        p.is_e4m3 = TEST_DTYPE == 2;
        p.is_local = a->local;
        p.scale_softmax = a->scale;
        p.softcap = a->softcap;
        if (p.window_size_left < 0 && p.window_size_right >= 0) p.window_size_left = p.seqlen_k - 1;
        if (p.window_size_left >= 0 && p.window_size_right < 0) p.window_size_right = p.seqlen_q - 1;
        p.arch = 90;
        p.num_sm = a->num_sm;
        p.pack_gqa = TEST_PACK;
        p.page_table = a->page_table;
        p.page_table_batch_stride = a->pages_per_batch;
        p.page_size = a->page_size > 0 ? a->page_size : 1;
        p.num_pages = a->num_pages;
        p.pagedkv_tma = a->page_size > 0 && !TEST_PAGED;
#if TEST_APPEND
        if (a->new_len > 0) {
            p.knew_ptr = a->k_new;
            p.vnew_ptr = a->v_new;
            p.seqlen_knew = a->new_len;
            p.total_knew = a->b * a->new_len;
            p.knew_batch_stride = a->knew_batch;
            p.knew_row_stride = a->knew_row;
            p.knew_head_stride = a->knew_head;
            p.vnew_batch_stride = a->vnew_batch;
            p.vnew_row_stride = a->vnew_row;
            p.vnew_head_stride = a->vnew_head;
        }
#endif
        p.q_descale_ptr = a->q_descale;
        p.k_descale_ptr = a->k_descale;
        p.v_descale_ptr = a->v_descale;
        p.q_descale_batch_stride = p.k_descale_batch_stride = p.v_descale_batch_stride = a->h;
        p.q_descale_head_stride = p.k_descale_head_stride = p.v_descale_head_stride = 1;
        p.oaccum_row_stride = a->dv_rounded;
        p.oaccum_head_stride = int64_t(a->sq) * a->dv_rounded;
        p.oaccum_batch_stride = int64_t(a->h) * p.oaccum_head_stride;
        p.oaccum_split_stride = int64_t(a->b) * p.oaccum_batch_stride;
        p.lseaccum_head_stride = a->sq;
        p.lseaccum_batch_stride = int64_t(a->h) * a->sq;
        p.lseaccum_split_stride = int64_t(a->b) * p.lseaccum_batch_stride;
#ifdef TEST_VLLM
        p.cp_world_size = 1;
        p.cp_rank = 0;
        p.varlen_sort_batches = false;
#else
        p.varlen_sort_batches = !p.is_local;
#endif
        p.head_swizzle = p.is_causal || p.is_local;
        const int b_rounded = (p.b + 3) / 4 * 4;
        const bool dynamic_split = a->varlen && p.num_splits > 1;
        const int vectors = (a->varlen ? 1 : 0)
#ifdef TEST_VLLM
                            + int(dynamic_split)
#else
                            + (a->varlen ? 1 : 0)
#endif
                            + int(a->varlen && p.varlen_sort_batches) + int(a->varlen && p.head_swizzle);
        if (a->varlen) {
#ifdef TEST_VLLM
            p.prepare_seqlen_q_ptr = a->metadata;
            p.num_splits_dynamic_ptr = dynamic_split ? a->metadata + b_rounded : nullptr;
            const int sort_index = dynamic_split ? 2 : 1;
#else
            p.num_splits_dynamic_ptr = a->metadata;
            p.num_m_blocks_ptr = a->metadata + b_rounded;
            const int sort_index = 2;
#endif
            p.varlen_batch_idx_ptr = p.varlen_sort_batches ? a->metadata + b_rounded * sort_index : nullptr;
            p.num_nheads_in_l2_ptr = p.head_swizzle ? a->metadata + b_rounded * (vectors - 1) : nullptr;
            p.prepare_varlen_pdl = true;
        }
        const bool needs_semaphore = ((p.is_causal || p.is_local) && p.num_splits == 1) || a->varlen;
        if (needs_semaphore) {
            p.tile_count_semaphore = a->metadata + b_rounded * vectors;
            if (!a->varlen) cudaMemsetAsync(p.tile_count_semaphore, 0, sizeof(int), stream);
        }
        run_mha_fwd_<90, Element, TEST_DIM, TEST_DIM_V, TEST_SPLIT, TEST_PAGED, TEST_SOFTCAP, TEST_PACK>(p, stream);
#if TEST_SPLIT
        if (p.num_splits > 1) {
            if (p.dv <= 64)
                run_mha_fwd_combine_<ElementOut, float, 64>(p, stream, true);
            else
                run_mha_fwd_combine_<ElementOut, float, 128>(p, stream, true);
        }
#endif
#endif
        return int(cudaGetLastError());
    } catch (std::exception const &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return -1;
    }
}
