#pragma once
#include "common.cuh"
#include <cub/cub.cuh>

// ============================================================
// Vectorized 2-Pass Data-Parallel GPU Structural Indexer
// ============================================================
// Cuts global memory traffic from 47 B/tok (7 full-stream passes) -> ~10 B/tok (2 vectorized uint4 passes)
// and eliminates d_delta, d_is_eof, d_is_brace, d_eof_prefix (~1.5 GB VRAM saved!):
//   Pass 1 (1 B/tok):  uint4 16-tok/thread scan -> block brace delta/count + atomic EOF gather
//   Middle (<0.05ms):  CUB scan on N/4096 blocks + sort num_tus EOFs + TU ranges & base depths
//   Pass 2 (9 B/tok):  uint4 scan + SMEM BlockScan -> coalesced int4 d_depth, uint4 d_match, direct 32-bit brace keys
//   Pass 3 (~0.5 B/tok): 32-bit CUB RadixSort on braces only (~2.5% of tokens) + link matched pairs

static constexpr uint32_t IDX_THREADS = 256;
static constexpr uint32_t IDX_EPT     = 16;
static constexpr uint32_t IDX_TILE    = IDX_THREADS * IDX_EPT; // 4096 tokens/block

__global__ void k_idx_block_reduce(
    const uint8_t* __restrict__ d_kind,
    uint32_t total_tokens,
    int32_t* __restrict__ d_blk_delta,
    uint32_t* __restrict__ d_blk_bcnt,
    uint32_t* __restrict__ d_eof_idx,
    uint32_t* __restrict__ d_num_eofs,
    uint32_t eof_cap)
{
    using BlockReduceI = cub::BlockReduce<int32_t, IDX_THREADS>;
    using BlockReduceU = cub::BlockReduce<uint32_t, IDX_THREADS>;
    __shared__ union {
        typename BlockReduceI::TempStorage ri;
        typename BlockReduceU::TempStorage ru;
    } s_tmp;

    uint32_t bid = blockIdx.x;
    uint32_t base = bid * IDX_TILE + threadIdx.x * IDX_EPT;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0;

    if (base + IDX_EPT <= total_tokens) {
        uint4 v = *(const uint4*)(d_kind + base);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) {
                    uint32_t pos = atomicAdd(d_num_eofs, 1u);
                    if (pos < eof_cap) d_eof_idx[pos] = base + wi * 4u + (uint32_t)b;
                }
            }
        }
    } else if (base < total_tokens) {
        uint32_t lim = total_tokens - base;
        for (uint32_t b = 0; b < lim; b++) {
            uint8_t k = d_kind[base + b];
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) {
                uint32_t pos = atomicAdd(d_num_eofs, 1u);
                if (pos < eof_cap) d_eof_idx[pos] = base + b;
            }
        }
    }

    int32_t blk_delta = BlockReduceI(s_tmp.ri).Sum(my_delta);
    __syncthreads();
    uint32_t blk_bcnt = BlockReduceU(s_tmp.ru).Sum(my_bcnt);
    if (threadIdx.x == 0) {
        d_blk_delta[bid] = blk_delta;
        d_blk_bcnt[bid]  = blk_bcnt;
    }
}

__global__ void k_idx_fill_tu_and_base_depth(
    const uint32_t* __restrict__ d_eof_idx,
    uint32_t num_tus,
    uint32_t total_tokens,
    const uint8_t* __restrict__ d_kind,
    const int32_t* __restrict__ d_blk_delta_pre,
    TuDesc* __restrict__ d_tus,
    int32_t* __restrict__ d_tu_base_depth)
{
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tus) return;
    uint32_t start = (t == 0) ? 0u : (d_eof_idx[t - 1u] + 1u);
    uint32_t end   = d_eof_idx[t];
    d_tus[t].tok_start = start;
    d_tus[t].tok_count = (end >= start) ? (end - start + 1u) : 0u;

    int32_t d = 0;
    if (start < total_tokens) {
        uint32_t bid = start >> 12;
        d = d_blk_delta_pre[bid];
        uint32_t b0 = bid << 12;
        for (uint32_t i = b0; i < start; i++) {
            uint8_t k = d_kind[i];
            if (k == TK_LBRACE) d++;
            else if (k == TK_RBRACE) d--;
        }
    }
    d_tu_base_depth[t] = d;
}

template <typename KeyT>
__global__ void k_idx_fused_emit(
    const uint8_t* __restrict__ d_kind,
    uint32_t total_tokens,
    const uint32_t* __restrict__ d_eof_idx,
    uint32_t total_eofs,
    uint32_t num_tus,
    const int32_t* __restrict__ d_blk_delta_pre,
    const uint32_t* __restrict__ d_blk_bcnt_pre,
    const int32_t* __restrict__ d_tu_base_depth,
    int32_t* __restrict__ d_depth,
    uint32_t* __restrict__ d_match,
    KeyT* __restrict__ d_keys_in,
    uint32_t* __restrict__ d_vals_in)
{
    using BlockScanI = cub::BlockScan<int32_t, IDX_THREADS>;
    using BlockScanU = cub::BlockScan<uint32_t, IDX_THREADS>;
    __shared__ union {
        typename BlockScanI::TempStorage si;
        typename BlockScanU::TempStorage su;
    } s_tmp;
    __shared__ __align__(16) int32_t s_depth[IDX_TILE];
    __shared__ uint32_t s_tu0;
    __shared__ uint32_t s_has_eof;
    __shared__ int32_t  s_blk_d0;
    __shared__ uint32_t s_blk_b0;
    __shared__ int32_t  s_tu_bdepth0;

    uint32_t bid = blockIdx.x;
    uint32_t block_base = bid * IDX_TILE;
    if (block_base >= total_tokens) return;
    uint32_t block_end = block_base + IDX_TILE;
    if (block_end > total_tokens) block_end = total_tokens;
    uint32_t block_len = block_end - block_base;

    if (threadIdx.x == 0) {
        // Binary search first EOF >= block_base -> exact TU index at block_base!
        uint32_t lo = 0, hi = total_eofs;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (d_eof_idx[mid] < block_base) lo = mid + 1u;
            else hi = mid;
        }
        s_tu0 = lo;
        s_has_eof = (lo < total_eofs && d_eof_idx[lo] < block_end) ? 1u : 0u;
        s_blk_d0 = d_blk_delta_pre[bid];
        s_blk_b0 = d_blk_bcnt_pre[bid];
        s_tu_bdepth0 = (lo < num_tus) ? d_tu_base_depth[lo] : 0;
    }
    __syncthreads();

    uint32_t tbase = block_base + threadIdx.x * IDX_EPT;
    uint8_t  ks[IDX_EPT];
    uint32_t tcnt = 0;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0;
    uint32_t my_eofs  = 0;

    if (tbase + IDX_EPT <= total_tokens) {
        tcnt = IDX_EPT;
        uint4 v = *(const uint4*)(d_kind + tbase);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                ks[wi * 4 + b] = k;
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) { my_eofs++; }
            }
        }
    } else if (tbase < total_tokens) {
        tcnt = total_tokens - tbase;
        for (uint32_t b = 0; b < tcnt; b++) {
            uint8_t k = d_kind[tbase + b];
            ks[b] = k;
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) { my_eofs++; }
        }
    }

    int32_t  t_d_off = 0;
    uint32_t t_b_off = 0;
    uint32_t t_e_off = 0;
    BlockScanI(s_tmp.si).ExclusiveSum(my_delta, t_d_off);
    __syncthreads();
    BlockScanU(s_tmp.su).ExclusiveSum(my_bcnt, t_b_off);
    if (s_has_eof) {
        __syncthreads();
        BlockScanU(s_tmp.su).ExclusiveSum(my_eofs, t_e_off);
    }

    int32_t  raw_d = s_blk_d0 + t_d_off;
    uint32_t bpos  = s_blk_b0 + t_b_off;
    uint32_t cur_tu = s_tu0 + t_e_off;
    int32_t  tu_bd  = s_has_eof ? ((cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0) : s_tu_bdepth0;
    uint32_t lbase  = threadIdx.x * IDX_EPT;

    for (uint32_t b = 0; b < tcnt; b++) {
        uint8_t k = ks[b];
        int32_t norm_d = raw_d - tu_bd;
        s_depth[lbase + b] = norm_d;
        if (k == TK_LBRACE || k == TK_RBRACE) {
            int32_t kd = (k == TK_RBRACE) ? (norm_d - 1) : norm_d;
            if (kd < 0) kd = 0;
            if constexpr (sizeof(KeyT) == 4) {
                d_keys_in[bpos] = ((uint32_t)cur_tu << 16) | ((uint32_t)kd & 0xFFFFu);
            } else {
                d_keys_in[bpos] = ((uint64_t)cur_tu << 24) | (uint64_t)(uint32_t)kd;
            }
            d_vals_in[bpos] = tbase + b;
            bpos++;
            raw_d += (k == TK_LBRACE) ? 1 : -1;
        } else if (k == TK_EOF && s_has_eof) {
            cur_tu++;
            tu_bd = (cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0;
        }
    }
    __syncthreads();

    // 100% unit-stride coalesced 128-bit stores for BOTH d_depth and d_match!
    uint32_t n4 = block_len >> 2;
    const int4* sd4 = (const int4*)s_depth;
    int4*       gd4 = (int4*)(d_depth + block_base);
    uint4*      gm4 = (uint4*)(d_match + block_base);
    uint4       ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = threadIdx.x; i < n4; i += IDX_THREADS) {
        gd4[i] = sd4[i];
        gm4[i] = ff4;
    }
    for (uint32_t i = (n4 << 2) + threadIdx.x; i < block_len; i += IDX_THREADS) {
        d_depth[block_base + i] = s_depth[i];
        d_match[block_base + i] = UINT32_MAX;
    }
}

template <typename KeyT>
__global__ void k_link_matched_braces(
    const KeyT* __restrict__ d_sorted_keys,
    const uint32_t* __restrict__ d_sorted_vals,
    uint32_t num_braces,
    const uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_match)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + 1 >= num_braces) return;
    if (d_sorted_keys[i] == d_sorted_keys[i + 1]) {
        uint32_t a = d_sorted_vals[i];
        uint32_t b = d_sorted_vals[i + 1];
        if (d_kind[a] == TK_LBRACE && d_kind[b] == TK_RBRACE) {
            d_match[a] = b;
            d_match[b] = a;
        }
    }
}

struct IdxDevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;
    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) CUDA_CHECK(cudaFree(ptr));
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
            cap = bytes;
        }
        return (T*)ptr;
    }
    void release() { if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; } }
};

struct GpuIdxCache {
    IdxDevBuf blk_delta, blk_delta_pre, blk_bcnt, blk_bcnt_pre;
    IdxDevBuf eof_raw, eof_sorted, num_eofs, tu_base_depth, cub_tmp;
    IdxDevBuf keys_in, keys_out, vals_in, vals_out, sort_tmp;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    void init_events() {
        if (!e0) CUDA_CHECK(cudaEventCreate(&e0));
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
    }
    void release_all() {
        blk_delta.release(); blk_delta_pre.release(); blk_bcnt.release(); blk_bcnt_pre.release();
        eof_raw.release(); eof_sorted.release(); num_eofs.release(); tu_base_depth.release(); cub_tmp.release();
        keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release(); sort_tmp.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
    }
};
static GpuIdxCache g_idx_cache;
inline void idx_release_cache() { g_idx_cache.release_all(); }

inline void run_gpu_structural_indexer(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_ms)
{
    uint32_t N = ts.total_tokens;
    if (N == 0) { out_ms = 0; return; }

    GpuIdxCache& I = g_idx_cache;
    I.init_events();

    uint32_t num_blocks = (N + IDX_TILE - 1u) / IDX_TILE;
    uint32_t eof_cap    = num_tus + 4096u;

    int32_t*  d_blk_delta     = I.blk_delta.ensure<int32_t>(num_blocks + 1u);
    int32_t*  d_blk_delta_pre = I.blk_delta_pre.ensure<int32_t>(num_blocks + 1u);
    uint32_t* d_blk_bcnt      = I.blk_bcnt.ensure<uint32_t>(num_blocks + 1u);
    uint32_t* d_blk_bcnt_pre  = I.blk_bcnt_pre.ensure<uint32_t>(num_blocks + 1u);
    uint32_t* d_eof_raw       = I.eof_raw.ensure<uint32_t>(eof_cap);
    uint32_t* d_eof_sorted    = I.eof_sorted.ensure<uint32_t>(eof_cap);
    uint32_t* d_num_eofs      = I.num_eofs.ensure<uint32_t>(2u);
    int32_t*  d_tu_base_depth = I.tu_base_depth.ensure<int32_t>(num_tus + 1u);

    size_t tb1 = 0, tb2 = 0, tb3 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb1, d_blk_delta, d_blk_delta_pre, num_blocks + 1u));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb2, d_blk_bcnt,  d_blk_bcnt_pre,  num_blocks + 1u));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, tb3, d_eof_raw, d_eof_sorted, eof_cap));
    size_t tb = tb1;
    if (tb2 > tb) tb = tb2;
    if (tb3 > tb) tb = tb3;
    void* d_temp = I.cub_tmp.ensure<uint8_t>(tb + 16u);

    CUDA_CHECK(cudaEventRecord(I.e0));
    CUDA_CHECK(cudaMemset(d_num_eofs, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_blk_delta + num_blocks, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_blk_bcnt  + num_blocks, 0, sizeof(uint32_t)));

    // Pass 1 (1 B/tok): uint4 scan -> block aggregates + atomic EOF gather!
    k_idx_block_reduce<<<num_blocks, IDX_THREADS>>>(
        ts.d_kind, N, d_blk_delta, d_blk_bcnt, d_eof_raw, d_num_eofs, eof_cap);

    // Middle (<0.05ms): scan block aggregates + sort EOF indices + compute TU base depths!
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_temp, tb1, d_blk_delta, d_blk_delta_pre, num_blocks + 1u));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_temp, tb2, d_blk_bcnt,  d_blk_bcnt_pre,  num_blocks + 1u));

    uint32_t total_eofs = 0, num_braces = 0;
    CUDA_CHECK(cudaMemcpy(&total_eofs, d_num_eofs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&num_braces, d_blk_bcnt_pre + num_blocks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (total_eofs > eof_cap) total_eofs = eof_cap;
    if (getenv("GPUCC_TRACE") && total_eofs != num_tus) {
        fprintf(stderr, "[TRACE-IDX-WARN] total_eofs=%u != num_tus=%u (N=%u)\n", total_eofs, num_tus, N);
        fflush(stderr);
    }

    uint32_t* d_eofs_final = d_eof_sorted;
    if (total_eofs > 1u) {
        size_t tb_es = tb;
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_temp, tb_es, d_eof_raw, d_eof_sorted, total_eofs));
    } else if (total_eofs == 1u) {
        d_eofs_final = d_eof_raw;
    } else {
        CUDA_CHECK(cudaMemset(d_eof_sorted, 0, sizeof(uint32_t) * (num_tus + 1u)));
    }

    k_idx_fill_tu_and_base_depth<<<(num_tus + 63u) / 64u, 64u>>>(
        d_eofs_final, num_tus, N, ts.d_kind, d_blk_delta_pre, d_tus, d_tu_base_depth);

    // Pass 2 (9 B/tok): fused uint4 depth emit + d_match init + direct brace key/val compaction!
    bool use_u32_keys = (num_tus < 65536u && total_eofs < 65536u);
    uint32_t* d_vals_in  = I.vals_in.ensure<uint32_t>(num_braces ? num_braces : 1u);
    uint32_t* d_vals_out = I.vals_out.ensure<uint32_t>(num_braces ? num_braces : 1u);

    if (use_u32_keys) {
        uint32_t* d_keys_in  = I.keys_in.ensure<uint32_t>(num_braces ? num_braces : 1u);
        uint32_t* d_keys_out = I.keys_out.ensure<uint32_t>(num_braces ? num_braces : 1u);
        k_idx_fused_emit<uint32_t><<<num_blocks, IDX_THREADS>>>(
            ts.d_kind, N, d_eofs_final, total_eofs, num_tus,
            d_blk_delta_pre, d_blk_bcnt_pre, d_tu_base_depth,
            ts.d_depth, ts.d_match, d_keys_in, d_vals_in);
        if (num_braces >= 2u) {
            int tu_bits = 1;
            uint32_t max_tu = (total_eofs > num_tus) ? total_eofs : num_tus;
            while ((1u << tu_bits) <= max_tu && tu_bits < 16) tu_bits++;
            int end_bit = 16 + tu_bits;
            size_t tb_sort = 0;
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, 0, end_bit));
            void* d_sort_tmp = I.sort_tmp.ensure<uint8_t>(tb_sort + 16u);
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_sort_tmp, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, 0, end_bit));
            k_link_matched_braces<uint32_t><<<(num_braces + 255u) / 256u, 256u>>>(
                d_keys_out, d_vals_out, num_braces, ts.d_kind, ts.d_match);
        }
    } else {
        uint64_t* d_keys_in  = I.keys_in.ensure<uint64_t>(num_braces ? num_braces : 1u);
        uint64_t* d_keys_out = I.keys_out.ensure<uint64_t>(num_braces ? num_braces : 1u);
        k_idx_fused_emit<uint64_t><<<num_blocks, IDX_THREADS>>>(
            ts.d_kind, N, d_eofs_final, total_eofs, num_tus,
            d_blk_delta_pre, d_blk_bcnt_pre, d_tu_base_depth,
            ts.d_depth, ts.d_match, d_keys_in, d_vals_in);
        if (num_braces >= 2u) {
            size_t tb_sort = 0;
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces));
            void* d_sort_tmp = I.sort_tmp.ensure<uint8_t>(tb_sort + 16u);
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_sort_tmp, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces));
            k_link_matched_braces<uint64_t><<<(num_braces + 255u) / 256u, 256u>>>(
                d_keys_out, d_vals_out, num_braces, ts.d_kind, ts.d_match);
        }
    }

    CUDA_CHECK(cudaEventRecord(I.e1));
    CUDA_CHECK(cudaEventSynchronize(I.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.e0, I.e1));
    out_ms = ms;
}
