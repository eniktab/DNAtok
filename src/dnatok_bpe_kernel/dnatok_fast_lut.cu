// DNAtok v2.2 Fast LUT & Layer-0 Fused CUDA Extension (dnatok_fast_lut.cu)
//
// Zero external dependencies beyond PyTorch + CUDA 12/13 (<cub/cub.cuh>).
// Provides three high-throughput GPU-native subsystems:
//   1. encode_1nt_py_batch:
//        C++17 PyUnicode_IS_ASCII zero-copy/mapped staging (releasing Python GIL)
//        + single-pass vectorized uint4 (16-byte) 1-nt LUT + start_lut + pad/mask
//        with ZERO cudaStreamSynchronize calls and exact trigger-byte fallback.
//   2. encode_kmer_py_batch:
//        Single-pass fused CUDA k-mer encoder supporting BOTH:
//          (a) Fixed-frame complete 5^k + partial-tail 5^r LUT + <dna>...</dna>
//              affixes (GENERator-v2, Carbon-500M, K5) in 1 kernel, 0 host syncs.
//          (b) Frame-shifting greedy [ACGT]{k}|N regex (NTv2, SegmentNT;
//              Co-Scientist CE 3A-3C) via 0-sync pure-ACGT fast path and exact
//              O(log L) parallel last_n / next_n cub::BlockScan on N-windows.
//   3. fused_embed_1nt_cuda:
//        Warp-per-token (32 lanes/token) Layer-0 byte->ID->embedding kernel
//        caching compact embedding tables (<= 32 KB) in __shared__ SRAM and
//        writing output activations via PTX cache-streaming stores
//        (st.global.cs.v4.u32) to bypass L2 Read-For-Ownership write-allocate.

#include <Python.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <torch/extension.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#define DNATOK_LUT_CHECK_CUDA(expr)                                             \
  do {                                                                          \
    cudaError_t _err = (expr);                                                  \
    if (_err != cudaSuccess) {                                                  \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" + \
                               std::to_string(__LINE__) + ": " +                \
                               cudaGetErrorString(_err));                       \
    }                                                                           \
  } while (0)

namespace {

constexpr int LUT_BLOCK = 256;

struct MaxI32Op {
  __device__ __forceinline__ int operator()(int a, int b) const {
    return (a > b) ? a : b;
  }
};

struct MinI32Op {
  __device__ __forceinline__ int operator()(int a, int b) const {
    return (a < b) ? a : b;
  }
};

// ---------------------------------------------------------------------------
// 1. Single-Nucleotide (1-nt) Vectorized uint4 & Variable-Length Kernels
// ---------------------------------------------------------------------------

// Equal-length 16-byte-aligned vectorized 1-nt kernel:
// Each thread processes 16 nucleotides (1x 128-bit uint4 read -> 8x 128-bit ulonglong2 writes).
__global__ void ascii_lut_1nt_vec16_kernel(
    const std::uint8_t* __restrict__ d_bytes,
    const std::int64_t* __restrict__ d_lut,
    const std::int64_t* __restrict__ d_start_lut,
    bool                             has_start_lut,
    int                              B,
    int                              T,
    std::int64_t* __restrict__       d_out_ids,
    std::int64_t* __restrict__       d_out_mask) {
  __shared__ std::int64_t sh_lut[256];
  __shared__ std::int64_t sh_start[256];

  const int tid = threadIdx.x;
  sh_lut[tid]   = d_lut[tid];
  sh_start[tid] = has_start_lut ? d_start_lut[tid] : d_lut[tid];
  __syncthreads();

  const std::int64_t total_vec = (static_cast<std::int64_t>(B) * T) >> 4;
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + tid;
  if (idx >= total_vec) return;

  const uint4 v = reinterpret_cast<const uint4*>(d_bytes)[idx];
  std::uint8_t b[16];
  std::memcpy(b, &v, 16);

  const std::int64_t byte_pos = idx << 4;
  const bool is_row_start = has_start_lut && ((byte_pos % T) == 0);

  ulonglong2* out_ids_v2 =
      reinterpret_cast<ulonglong2*>(d_out_ids + byte_pos);
  ulonglong2* out_msk_v2 =
      reinterpret_cast<ulonglong2*>(d_out_mask + byte_pos);
  const ulonglong2 ones2 = make_ulonglong2(1ULL, 1ULL);

  #pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int k0 = p << 1;
    const int k1 = k0 + 1;
    const std::int64_t id0 =
        (p == 0 && is_row_start) ? sh_start[b[0]] : sh_lut[b[k0]];
    const std::int64_t id1 = sh_lut[b[k1]];
    out_ids_v2[p] = make_ulonglong2(static_cast<unsigned long long>(id0),
                                    static_cast<unsigned long long>(id1));
    out_msk_v2[p] = ones2;
  }
}

// General equal/variable-length 1-nt kernel with right/left padding + start_lut
__global__ void ascii_lut_1nt_general_kernel(
    const std::uint8_t* __restrict__ d_bytes,
    const std::int64_t* __restrict__ d_offs,
    const std::int64_t* __restrict__ d_lut,
    const std::int64_t* __restrict__ d_start_lut,
    bool                             has_start_lut,
    std::int64_t                     pad_id,
    bool                             left_pad,
    int                              B,
    int                              T_max,
    std::int64_t* __restrict__       d_out_ids,
    std::int64_t* __restrict__       d_out_mask) {
  __shared__ std::int64_t sh_lut[256];
  __shared__ std::int64_t sh_start[256];

  const int tid = threadIdx.x;
  sh_lut[tid]   = d_lut[tid];
  sh_start[tid] = has_start_lut ? d_start_lut[tid] : d_lut[tid];
  __syncthreads();

  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + tid;
  if (row >= B || col >= T_max) return;

  const std::int64_t s_off = d_offs[row];
  const int L = static_cast<int>(d_offs[row + 1] - s_off);
  const std::size_t dst_idx = static_cast<std::size_t>(row) * T_max + col;

  if (!left_pad) {
    if (col < L) {
      const std::uint8_t c = d_bytes[s_off + col];
      d_out_ids[dst_idx]  = (has_start_lut && col == 0) ? sh_start[c] : sh_lut[c];
      d_out_mask[dst_idx] = 1LL;
    } else {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
    }
  } else {
    const int pad_n = T_max - L;
    if (col >= pad_n && L > 0) {
      const int rel = col - pad_n;
      const std::uint8_t c = d_bytes[s_off + rel];
      d_out_ids[dst_idx]  = (has_start_lut && rel == 0) ? sh_start[c] : sh_lut[c];
      d_out_mask[dst_idx] = 1LL;
    } else {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Single-Pass Fused CUDA k-mer Kernels (Fixed-Frame & Phase-Shifting)
// ---------------------------------------------------------------------------

// Single-pass fixed-frame OR pure-ACGT k-mer kernel (0 host syncs!):
// Handles arbitrary B, equal or variable sequence lengths, partial tails (either
// single tail-LUT token as in GENERator-v2 / Carbon-500M OR r single-base tokens
// as in NTv2 / SegmentNT / K5), <dna>...</dna> prefix/suffix tokens, and
// right/left padding + attention_mask in ONE launch!
__global__ void kmer_fixed_or_pure_fused_kernel(
    const std::uint8_t* __restrict__ d_bytes,
    const std::int64_t* __restrict__ d_offs,
    const std::int32_t* __restrict__ d_row_tok_lens,
    const std::int8_t* __restrict__  d_eff_base5,      // [256]
    const std::int64_t* __restrict__ d_kmer_lut,       // [5^k]
    const std::int64_t* __restrict__ d_tail_lut,       // packed 5^1 .. 5^{k-1}
    const std::int32_t* __restrict__ d_tail_offs,      // [8], -1 => r single-base tokens
    const std::int64_t* __restrict__ d_single_ids,     // [5] (A,C,G,T,N)
    const std::int64_t* __restrict__ d_prefix_ids,
    int                              pre_n,
    const std::int64_t* __restrict__ d_suffix_ids,
    int                              suf_n,
    int                              k,
    std::int64_t                     pad_id,
    bool                             left_pad,
    int                              B,
    int                              max_tok_cols,
    std::int64_t* __restrict__       d_out_ids,
    std::int64_t* __restrict__       d_out_mask) {
  __shared__ std::int8_t  sh_b5[256];
  __shared__ std::int64_t sh_single[5];
  __shared__ std::int32_t sh_tail_offs[8];
  __shared__ std::int64_t sh_pre[8];
  __shared__ std::int64_t sh_suf[8];

  const int tid = threadIdx.x;
  sh_b5[tid] = d_eff_base5[tid];
  if (tid < 5) sh_single[tid] = d_single_ids[tid];
  if (tid < 8) sh_tail_offs[tid] = d_tail_offs[tid];
  if (tid < pre_n && tid < 8) sh_pre[tid] = d_prefix_ids[tid];
  if (tid < suf_n && tid < 8) sh_suf[tid] = d_suffix_ids[tid];
  __syncthreads();

  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + tid;
  if (row >= B || col >= max_tok_cols) return;

  const int row_toks = d_row_tok_lens[row];
  const std::size_t dst_idx = static_cast<std::size_t>(row) * max_tok_cols + col;

  int t_idx = col;
  if (left_pad) {
    const int pad_n = max_tok_cols - row_toks;
    if (col < pad_n) {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
      return;
    }
    t_idx = col - pad_n;
  } else {
    if (col >= row_toks) {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
      return;
    }
  }

  // Emit valid token at logical token index t_idx in [0, row_toks)
  d_out_mask[dst_idx] = 1LL;
  if (t_idx < pre_n) {
    d_out_ids[dst_idx] = (t_idx < 8) ? sh_pre[t_idx] : d_prefix_ids[t_idx];
    return;
  }
  if (t_idx >= row_toks - suf_n) {
    const int s_i = t_idx - (row_toks - suf_n);
    d_out_ids[dst_idx] = (s_i < 8) ? sh_suf[s_i] : d_suffix_ids[s_i];
    return;
  }

  const std::int64_t s_off = d_offs[row];
  const int L = static_cast<int>(d_offs[row + 1] - s_off);
  const int full_kmers = L / k;
  const int core_idx = t_idx - pre_n;

  if (core_idx < full_kmers) {
    const std::int64_t base_pos = s_off + static_cast<std::int64_t>(core_idx) * k;
    int idx5 = 0;
    for (int m = 0; m < k; ++m) {
      idx5 = idx5 * 5 + static_cast<int>(sh_b5[d_bytes[base_pos + m]]);
    }
    d_out_ids[dst_idx] = __ldg(&d_kmer_lut[idx5]);
    return;
  }

  // Partial tail token(s)
  const int rem = L - full_kmers * k;
  const int t_off = sh_tail_offs[rem];
  if (t_off >= 0) {
    const std::int64_t tail_pos = s_off + static_cast<std::int64_t>(full_kmers) * k;
    int idx5_r = 0;
    for (int m = 0; m < rem; ++m) {
      idx5_r = idx5_r * 5 + static_cast<int>(sh_b5[d_bytes[tail_pos + m]]);
    }
    d_out_ids[dst_idx] = __ldg(&d_tail_lut[t_off + idx5_r]);
  } else {
    const int rem_i = core_idx - full_kmers;
    const std::uint8_t c = d_bytes[s_off + static_cast<std::int64_t>(full_kmers) * k + rem_i];
    d_out_ids[dst_idx] = sh_single[sh_b5[c]];
  }
}

// Exact Co-Scientist Area-3 Frame-Shifting [ACGT]{k}|N Parallel Scan Kernel (SRAM tier <= 4096 bp)
// 1 CTA = 256 threads per sequence; 20 KB shared memory; handles arbitrary 'N' positions & lengths!
__global__ void kmer_phase_shift_sram_kernel(
    const std::uint8_t* __restrict__ d_bytes,
    const std::int64_t* __restrict__ d_offs,
    const std::int8_t* __restrict__  d_eff_base5,
    const std::int64_t* __restrict__ d_kmer_lut,
    const std::int64_t* __restrict__ d_single_ids,
    const std::int64_t* __restrict__ d_prefix_ids,
    int                              pre_n,
    const std::int64_t* __restrict__ d_suffix_ids,
    int                              suf_n,
    int                              k,
    int                              raw_stride,
    std::int64_t* __restrict__       d_raw_toks,
    std::int32_t* __restrict__       d_lengths,
    std::int32_t* __restrict__       d_max_len) {
  constexpr int MAX_S = 4096;
  using BlockScanI32 = cub::BlockScan<int, LUT_BLOCK>;

  __shared__ typename BlockScanI32::TempStorage scan_storage;
  __shared__ std::int8_t  sh_lut_b5[256];
  __shared__ std::int64_t sh_single[5];
  __shared__ std::uint8_t sh_seq[MAX_S];
  __shared__ std::int16_t sh_last_n[MAX_S];
  __shared__ std::int16_t sh_next_n[MAX_S];
  __shared__ int          sh_carry;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  sh_lut_b5[tid] = d_eff_base5[tid];
  if (tid < 5) sh_single[tid] = d_single_ids[tid];
  __syncthreads();

  const std::int64_t s_off = d_offs[row];
  const int L = static_cast<int>(d_offs[row + 1] - s_off);
  std::int64_t* row_out = d_raw_toks + static_cast<std::size_t>(row) * raw_stride;

  for (int j = tid; j < L; j += LUT_BLOCK) {
    sh_seq[j] = static_cast<std::uint8_t>(sh_lut_b5[d_bytes[s_off + j]]);
  }
  if (tid == 0) sh_carry = -1;
  __syncthreads();

  // Pass 1: Forward InclusiveMax scan -> sh_last_n[j] = p(j) in [-1, L-1]
  for (int base = 0; base < L; base += LUT_BLOCK) {
    const int j = base + tid;
    const int val = (j < L && sh_seq[j] == 4u) ? j : -1;
    int inc_max = -1;
    int agg_max = -1;
    BlockScanI32(scan_storage).InclusiveScan(val, inc_max, MaxI32Op{}, agg_max);
    const int p_j = (sh_carry > inc_max) ? sh_carry : inc_max;
    if (j < L) sh_last_n[j] = static_cast<std::int16_t>(p_j);
    __syncthreads();
    if (tid == 0 && agg_max > sh_carry) sh_carry = agg_max;
    __syncthreads();
  }

  // Pass 2: Reverse InclusiveMin scan -> sh_next_n[j] = q(j) in [0, L]
  if (tid == 0) sh_carry = L;
  __syncthreads();
  const int num_tiles = (L + LUT_BLOCK - 1) / LUT_BLOCK;
  for (int t = num_tiles - 1; t >= 0; --t) {
    const int j = t * LUT_BLOCK + (LUT_BLOCK - 1 - tid);
    const int val = (j < L && sh_seq[j] == 4u) ? j : L;
    int inc_min = L;
    int agg_min = L;
    BlockScanI32(scan_storage).InclusiveScan(val, inc_min, MinI32Op{}, agg_min);
    const int q_j = (sh_carry < inc_min) ? sh_carry : inc_min;
    if (j < L) sh_next_n[j] = static_cast<std::int16_t>(q_j);
    __syncthreads();
    if (tid == 0 && agg_min < sh_carry) sh_carry = agg_min;
    __syncthreads();
  }

  // Write prefix tokens & initialize output cursor
  for (int p = tid; p < pre_n; p += LUT_BLOCK) {
    row_out[p] = d_prefix_ids[p];
  }
  if (tid == 0) sh_carry = pre_n;
  __syncthreads();

  // Pass 3: Exact [ACGT]{k}|N emission + ExclusiveSum compaction
  for (int base = 0; base < L; base += LUT_BLOCK) {
    const int j = base + tid;
    int emit = 0;
    std::int64_t tok = 0;
    if (j < L) {
      const int p = static_cast<int>(sh_last_n[j]);
      const int q = static_cast<int>(sh_next_n[j]);
      if (j == p) {
        emit = 1;
        tok  = sh_single[4];
      } else {
        const int rel      = j - (p + 1);
        const int run_len  = q - (p + 1);
        const int full_end = (run_len / k) * k;
        if (rel < full_end) {
          if ((rel % k) == 0) {
            int idx5 = 0;
            for (int m = 0; m < k; ++m) {
              idx5 = idx5 * 5 + static_cast<int>(sh_seq[j + m]);
            }
            emit = 1;
            tok  = __ldg(&d_kmer_lut[idx5]);
          }
        } else {
          emit = 1;
          tok  = sh_single[sh_seq[j]];
        }
      }
    }
    int off_local = 0;
    int tile_agg  = 0;
    BlockScanI32(scan_storage).ExclusiveSum(emit, off_local, tile_agg);
    if (emit) {
      row_out[sh_carry + off_local] = tok;
    }
    __syncthreads();
    if (tid == 0) sh_carry += tile_agg;
    __syncthreads();
  }

  const int core_end = sh_carry;
  for (int s = tid; s < suf_n; s += LUT_BLOCK) {
    row_out[core_end + s] = d_suffix_ids[s];
  }
  const int final_len = core_end + suf_n;
  if (tid == 0) {
    d_lengths[row] = final_len;
    atomicMax(d_max_len, final_len);
  }
}

// Global-workspace phase-shifting kernel for ultralong sequences (L > 4096 bp, up to 131 kbp+)
__global__ void kmer_phase_shift_global_kernel(
    const std::uint8_t* __restrict__ d_bytes,
    const std::int64_t* __restrict__ d_offs,
    const std::int8_t* __restrict__  d_eff_base5,
    const std::int64_t* __restrict__ d_kmer_lut,
    const std::int64_t* __restrict__ d_single_ids,
    const std::int64_t* __restrict__ d_prefix_ids,
    int                              pre_n,
    const std::int64_t* __restrict__ d_suffix_ids,
    int                              suf_n,
    int                              k,
    int                              ws_stride,
    std::int32_t* __restrict__       d_last_n_ws,
    std::int32_t* __restrict__       d_next_n_ws,
    int                              raw_stride,
    std::int64_t* __restrict__       d_raw_toks,
    std::int32_t* __restrict__       d_lengths,
    std::int32_t* __restrict__       d_max_len) {
  using BlockScanI32 = cub::BlockScan<int, LUT_BLOCK>;
  __shared__ typename BlockScanI32::TempStorage scan_storage;
  __shared__ std::int8_t  sh_lut_b5[256];
  __shared__ std::int64_t sh_single[5];
  __shared__ int          sh_carry;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  sh_lut_b5[tid] = d_eff_base5[tid];
  if (tid < 5) sh_single[tid] = d_single_ids[tid];
  __syncthreads();

  const std::int64_t s_off = d_offs[row];
  const int L = static_cast<int>(d_offs[row + 1] - s_off);
  std::int32_t* last_n = d_last_n_ws + static_cast<std::size_t>(row) * ws_stride;
  std::int32_t* next_n = d_next_n_ws + static_cast<std::size_t>(row) * ws_stride;
  std::int64_t* row_out = d_raw_toks + static_cast<std::size_t>(row) * raw_stride;

  if (tid == 0) sh_carry = -1;
  __syncthreads();
  for (int base = 0; base < L; base += LUT_BLOCK) {
    const int j = base + tid;
    const int val = (j < L && sh_lut_b5[d_bytes[s_off + j]] == 4) ? j : -1;
    int inc_max = -1, agg_max = -1;
    BlockScanI32(scan_storage).InclusiveScan(val, inc_max, MaxI32Op{}, agg_max);
    if (j < L) last_n[j] = (sh_carry > inc_max) ? sh_carry : inc_max;
    __syncthreads();
    if (tid == 0 && agg_max > sh_carry) sh_carry = agg_max;
    __syncthreads();
  }

  if (tid == 0) sh_carry = L;
  __syncthreads();
  const int num_tiles = (L + LUT_BLOCK - 1) / LUT_BLOCK;
  for (int t = num_tiles - 1; t >= 0; --t) {
    const int j = t * LUT_BLOCK + (LUT_BLOCK - 1 - tid);
    const int val = (j < L && sh_lut_b5[d_bytes[s_off + j]] == 4) ? j : L;
    int inc_min = L, agg_min = L;
    BlockScanI32(scan_storage).InclusiveScan(val, inc_min, MinI32Op{}, agg_min);
    if (j < L) next_n[j] = (sh_carry < inc_min) ? sh_carry : inc_min;
    __syncthreads();
    if (tid == 0 && agg_min < sh_carry) sh_carry = agg_min;
    __syncthreads();
  }

  for (int p = tid; p < pre_n; p += LUT_BLOCK) row_out[p] = d_prefix_ids[p];
  if (tid == 0) sh_carry = pre_n;
  __syncthreads();

  for (int base = 0; base < L; base += LUT_BLOCK) {
    const int j = base + tid;
    int emit = 0;
    std::int64_t tok = 0;
    if (j < L) {
      const int p = last_n[j];
      const int q = next_n[j];
      if (j == p) {
        emit = 1;
        tok  = sh_single[4];
      } else {
        const int rel      = j - (p + 1);
        const int run_len  = q - (p + 1);
        const int full_end = (run_len / k) * k;
        if (rel < full_end) {
          if ((rel % k) == 0) {
            int idx5 = 0;
            for (int m = 0; m < k; ++m) {
              idx5 = idx5 * 5 + static_cast<int>(sh_lut_b5[d_bytes[s_off + j + m]]);
            }
            emit = 1;
            tok  = __ldg(&d_kmer_lut[idx5]);
          }
        } else {
          emit = 1;
          tok  = sh_single[sh_lut_b5[d_bytes[s_off + j]]];
        }
      }
    }
    int off_local = 0, tile_agg = 0;
    BlockScanI32(scan_storage).ExclusiveSum(emit, off_local, tile_agg);
    if (emit) row_out[sh_carry + off_local] = tok;
    __syncthreads();
    if (tid == 0) sh_carry += tile_agg;
    __syncthreads();
  }

  const int core_end = sh_carry;
  for (int s = tid; s < suf_n; s += LUT_BLOCK) row_out[core_end + s] = d_suffix_ids[s];
  const int final_len = core_end + suf_n;
  if (tid == 0) {
    d_lengths[row] = final_len;
    atomicMax(d_max_len, final_len);
  }
}

__global__ void kmer_pad_mask_epilogue_kernel(
    const std::int64_t* __restrict__ d_raw_toks,
    int                              raw_stride,
    const std::int32_t* __restrict__ d_lengths,
    std::int64_t                     pad_id,
    bool                             left_pad,
    int                              B,
    int                              out_cols,
    std::int64_t* __restrict__       d_out_ids,
    std::int64_t* __restrict__       d_out_mask) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= B || col >= out_cols) return;

  const int L = d_lengths[row];
  const std::size_t dst_idx = static_cast<std::size_t>(row) * out_cols + col;
  const std::int64_t* src = d_raw_toks + static_cast<std::size_t>(row) * raw_stride;

  if (!left_pad) {
    if (col < L) {
      d_out_ids[dst_idx]  = src[col];
      d_out_mask[dst_idx] = 1LL;
    } else {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
    }
  } else {
    const int pad_n = out_cols - L;
    if (col >= pad_n && L > 0) {
      d_out_ids[dst_idx]  = src[col - pad_n];
      d_out_mask[dst_idx] = 1LL;
    } else {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Layer-0 Fused Byte -> ID -> Embedding Kernel (__shared__ W_emb + __stcs)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void store_streaming_u4(uint4* dst, const uint4& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *dst = v;
#endif
}

// 1 warp (32 lanes) per token; 8 warps = 256 threads = 8 tokens per CTA!
// Caches the entire embedding table in __shared__ SRAM when V * row_bytes <= 32 KB,
// and streams 128-bit uint4 writes past L2 RFO write-allocate via st.global.cs.v4.u32!
__global__ void fused_tokenize_embed_vec16_kernel(
    const std::uint8_t* __restrict__ d_ascii,
    const std::int64_t* __restrict__ d_lut,
    const std::int64_t* __restrict__ d_start_lut,
    bool                             has_start_lut,
    const uint4* __restrict__        d_emb_u4,
    uint4* __restrict__              d_out_u4,
    int                              B,
    int                              T,
    int                              V,
    int                              D_u4,
    bool                             use_smem_emb) {
  extern __shared__ uint4 sh_emb_u4[];
  __shared__ std::int32_t sh_lut[256];
  __shared__ std::int32_t sh_start[256];

  const int tid = threadIdx.x;
  sh_lut[tid]   = static_cast<std::int32_t>(d_lut[tid]);
  sh_start[tid] = static_cast<std::int32_t>(has_start_lut ? d_start_lut[tid] : d_lut[tid]);

  if (use_smem_emb) {
    const int total_u4 = V * D_u4;
    for (int i = tid; i < total_u4; i += LUT_BLOCK) {
      sh_emb_u4[i] = __ldg(&d_emb_u4[i]);
    }
  }
  __syncthreads();

  const int warp_id  = tid >> 5;
  const int lane     = tid & 31;
  const std::int64_t tok_idx =
      static_cast<std::int64_t>(blockIdx.x) * (LUT_BLOCK >> 5) + warp_id;
  const std::int64_t total_toks = static_cast<std::int64_t>(B) * T;
  if (tok_idx >= total_toks) return;

  int tok_id = 0;
  if (lane == 0) {
    const std::uint8_t c = d_ascii[tok_idx];
    const bool is_col0   = has_start_lut && ((tok_idx % T) == 0);
    tok_id = is_col0 ? sh_start[c] : sh_lut[c];
    if (tok_id < 0) tok_id = 0;
    if (tok_id >= V) tok_id = V - 1;
  }
  tok_id = __shfl_sync(0xFFFFFFFFu, tok_id, 0);

  uint4* dst = d_out_u4 + tok_idx * D_u4;
  if (use_smem_emb) {
    const uint4* src = sh_emb_u4 + tok_id * D_u4;
    for (int v = lane; v < D_u4; v += 32) {
      store_streaming_u4(dst + v, src[v]);
    }
  } else {
    const uint4* src = d_emb_u4 + static_cast<std::size_t>(tok_id) * D_u4;
    for (int v = lane; v < D_u4; v += 32) {
      store_streaming_u4(dst + v, __ldg(src + v));
    }
  }
}

// Scalar fallback for unaligned / odd-D embedding dimensions (bit-identical for all D)
template <typename elem_t>
__global__ void fused_tokenize_embed_scalar_kernel(
    const std::uint8_t* __restrict__ d_ascii,
    const std::int64_t* __restrict__ d_lut,
    const std::int64_t* __restrict__ d_start_lut,
    bool                             has_start_lut,
    const elem_t* __restrict__       d_emb,
    elem_t* __restrict__             d_out,
    int                              B,
    int                              T,
    int                              V,
    int                              D) {
  __shared__ std::int32_t sh_lut[256];
  __shared__ std::int32_t sh_start[256];

  const int tid = threadIdx.x;
  sh_lut[tid]   = static_cast<std::int32_t>(d_lut[tid]);
  sh_start[tid] = static_cast<std::int32_t>(has_start_lut ? d_start_lut[tid] : d_lut[tid]);
  __syncthreads();

  const int warp_id = tid >> 5;
  const int lane    = tid & 31;
  const std::int64_t tok_idx =
      static_cast<std::int64_t>(blockIdx.x) * (LUT_BLOCK >> 5) + warp_id;
  const std::int64_t total_toks = static_cast<std::int64_t>(B) * T;
  if (tok_idx >= total_toks) return;

  int tok_id = 0;
  if (lane == 0) {
    const std::uint8_t c = d_ascii[tok_idx];
    const bool is_col0   = has_start_lut && ((tok_idx % T) == 0);
    tok_id = is_col0 ? sh_start[c] : sh_lut[c];
    if (tok_id < 0) tok_id = 0;
    if (tok_id >= V) tok_id = V - 1;
  }
  tok_id = __shfl_sync(0xFFFFFFFFu, tok_id, 0);

  const elem_t* src = d_emb + static_cast<std::size_t>(tok_id) * D;
  elem_t* dst       = d_out + tok_idx * D;
  for (int d = lane; d < D; d += 32) {
    dst[d] = src[d];
  }
}

// ---------------------------------------------------------------------------
// Mapped / Pinned Host Ring Slot (4-slot pipeline for async overlap)
// ---------------------------------------------------------------------------

struct FastLutSlot {
  std::uint8_t* h_bytes    = nullptr;
  std::uint8_t* d_bytes    = nullptr;
  std::size_t   bytes_cap  = 0;

  std::int64_t* h_offs     = nullptr;
  std::int64_t* d_offs     = nullptr;
  std::size_t   offs_cap   = 0;

  std::int32_t* h_meta     = nullptr;  // per-row tok lens + static tables + scalars
  std::int32_t* d_meta     = nullptr;
  std::size_t   meta_cap   = 0;

  cudaEvent_t   done_ev    = nullptr;
  bool          ev_valid   = false;

  void init_event() {
    if (!ev_valid) {
      DNATOK_LUT_CHECK_CUDA(cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming));
      ev_valid = true;
    }
  }

  void ensure_bytes(std::size_t need) {
    if (need <= bytes_cap && h_bytes != nullptr) return;
    if (h_bytes) {
      cudaFreeHost(h_bytes);
      h_bytes = nullptr;
      d_bytes = nullptr;
    }
    std::size_t cap = std::max<std::size_t>(need, 65536);
    if (cap >= (1ULL << 20)) {
      cap = (cap + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    }
    DNATOK_LUT_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_bytes), cap,
                                        cudaHostAllocMapped));
    DNATOK_LUT_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_bytes),
                                                   h_bytes, 0));
    bytes_cap = cap;
  }

  void ensure_offs(std::size_t need_elems) {
    if (need_elems <= offs_cap && h_offs != nullptr) return;
    if (h_offs) {
      cudaFreeHost(h_offs);
      h_offs = nullptr;
      d_offs = nullptr;
    }
    std::size_t cap = std::max<std::size_t>(need_elems, 1024);
    DNATOK_LUT_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_offs),
                                        cap * sizeof(std::int64_t),
                                        cudaHostAllocMapped));
    DNATOK_LUT_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_offs),
                                                   h_offs, 0));
    offs_cap = cap;
  }

  void ensure_meta(std::size_t need_i32) {
    if (need_i32 <= meta_cap && h_meta != nullptr) return;
    if (h_meta) {
      cudaFreeHost(h_meta);
      h_meta = nullptr;
      d_meta = nullptr;
    }
    std::size_t cap = std::max<std::size_t>(need_i32, 2048);
    DNATOK_LUT_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_meta),
                                        cap * sizeof(std::int32_t),
                                        cudaHostAllocMapped));
    DNATOK_LUT_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_meta),
                                                   h_meta, 0));
    meta_cap = cap;
  }

  void destroy() noexcept {
    if (ev_valid && done_ev) {
      cudaEventDestroy(done_ev);
      done_ev  = nullptr;
      ev_valid = false;
    }
    if (h_bytes) { cudaFreeHost(h_bytes); h_bytes = nullptr; d_bytes = nullptr; bytes_cap = 0; }
    if (h_offs)  { cudaFreeHost(h_offs);  h_offs  = nullptr; d_offs  = nullptr; offs_cap  = 0; }
    if (h_meta)  { cudaFreeHost(h_meta);  h_meta  = nullptr; d_meta  = nullptr; meta_cap  = 0; }
  }
};

class DNATokFastLUT {
public:
  DNATokFastLUT() {
    DNATOK_LUT_CHECK_CUDA(cudaGetDevice(&device_id_));
    cudaDeviceProp prop{};
    DNATOK_LUT_CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id_));
    is_integrated_ = (prop.integrated != 0 && prop.canMapHostMemory != 0);
  }

  ~DNATokFastLUT() {
    for (auto& s : ring_) s.destroy();
  }

  // -------------------------------------------------------------------------
  // 1-nt Zero-Copy C++17 Staging + Single-Pass Vectorized LUT (0 Host Syncs!)
  // -------------------------------------------------------------------------
  std::tuple<torch::Tensor, torch::Tensor, bool>
  encode_1nt_py_batch(
      pybind11::sequence py_seqs,
      torch::Tensor      lut256_cuda,
      torch::Tensor      start_lut256_cuda,
      bool               has_start_lut,
      const std::string& trig_mask_bytes,
      std::int64_t       pad_id,
      bool               left_pad) {
    c10::cuda::CUDAGuard device_guard(device_id_);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id_).stream();
    auto dev_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_id_);

    const int B = static_cast<int>(pybind11::len(py_seqs));
    if (B == 0) {
      return {torch::empty({0, 0}, dev_i64), torch::empty({0, 0}, dev_i64), true};
    }

    if (static_cast<int>(raw_ptrs_.size()) < B) {
      raw_ptrs_.resize(B);
      raw_lens_.resize(B);
    }

    PyObject* seq_obj = py_seqs.ptr();
    const bool is_fast = PyList_CheckExact(seq_obj) || PyTuple_CheckExact(seq_obj);
    int T_min = INT32_MAX;
    int T_max = 0;
    std::int64_t total_bytes = 0;

    for (int i = 0; i < B; ++i) {
      PyObject* item = is_fast
          ? (PyList_CheckExact(seq_obj) ? PyList_GET_ITEM(seq_obj, i)
                                        : PyTuple_GET_ITEM(seq_obj, i))
          : py_seqs[i].ptr();
      if (!PyUnicode_Check(item) || !PyUnicode_IS_ASCII(item)) {
        return {torch::Tensor(), torch::Tensor(), false};
      }
      const char* p  = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(item));
      const int   sz = static_cast<int>(PyUnicode_GET_LENGTH(item));
      raw_ptrs_[i] = p;
      raw_lens_[i] = static_cast<std::size_t>(sz);
      if (sz < T_min) T_min = sz;
      if (sz > T_max) T_max = sz;
      total_bytes += sz;
    }

    if (T_max == 0) {
      return {torch::empty({B, 0}, dev_i64), torch::empty({B, 0}, dev_i64), true};
    }

    // Check trigger bytes in cached L1 Python string memory before touching DMA buffers!
    if (trig_mask_bytes.size() >= 128) {
      const auto* tm = reinterpret_cast<const std::uint8_t*>(trig_mask_bytes.data());
      bool has_any_trig = false;
      for (int c = 0; c < 128; ++c) {
        if (tm[c] != 0) { has_any_trig = true; break; }
      }
      if (has_any_trig) {
        bool triggered = false;
        pybind11::gil_scoped_release release_gil;
        for (int i = 0; i < B; ++i) {
          const auto* u = reinterpret_cast<const std::uint8_t*>(raw_ptrs_[i]);
          const std::size_t sz = raw_lens_[i];
          std::uint8_t acc = 0;
          std::size_t j = 0;
          for (; j + 8 <= sz; j += 8) {
            acc |= tm[u[j]] | tm[u[j + 1]] | tm[u[j + 2]] | tm[u[j + 3]]
                 | tm[u[j + 4]] | tm[u[j + 5]] | tm[u[j + 6]] | tm[u[j + 7]];
          }
          for (; j < sz; ++j) acc |= tm[u[j]];
          if (acc != 0) {
            triggered = true;
            break;
          }
        }
        if (triggered) {
          return {torch::Tensor(), torch::Tensor(), false};
        }
      }
    }

    FastLutSlot& slot = ring_[ring_cursor_++ & 3];
    slot.init_event();
    DNATOK_LUT_CHECK_CUDA(cudaEventSynchronize(slot.done_ev));
    slot.ensure_offs(static_cast<std::size_t>(B + 1));
    slot.ensure_bytes(static_cast<std::size_t>(std::max<std::int64_t>(16, total_bytes)));

    slot.h_offs[0] = 0;
    for (int i = 0; i < B; ++i) {
      slot.h_offs[i + 1] = slot.h_offs[i] + static_cast<std::int64_t>(raw_lens_[i]);
    }

    {
      pybind11::gil_scoped_release release_gil;
      #ifdef _OPENMP
      const int n_omp = is_integrated_ ? 4 : 8;
      #pragma omp parallel for num_threads(n_omp) if(total_bytes >= 262144 && B >= 8)
      #endif
      for (int i = 0; i < B; ++i) {
        const std::size_t sz = raw_lens_[i];
        if (sz > 0) {
          std::memcpy(slot.h_bytes + slot.h_offs[i], raw_ptrs_[i], sz);
        }
      }
    }

    const std::uint8_t* d_bytes_ptr = slot.d_bytes;
    const std::int64_t* d_offs_ptr  = slot.d_offs;
    if (!is_integrated_) {
      ensure_discrete_ws(total_bytes, B + 1, 0);
      DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
          ws_dev_bytes_.data_ptr<std::uint8_t>(), slot.h_bytes,
          static_cast<std::size_t>(total_bytes), cudaMemcpyHostToDevice, stream));
      if (T_min != T_max || (T_max & 15) != 0) {
        DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
            ws_dev_offs_.data_ptr<std::int64_t>(), slot.h_offs,
            static_cast<std::size_t>(B + 1) * sizeof(std::int64_t),
            cudaMemcpyHostToDevice, stream));
      }
      d_bytes_ptr = ws_dev_bytes_.data_ptr<std::uint8_t>();
      d_offs_ptr  = ws_dev_offs_.data_ptr<std::int64_t>();
    }

    torch::Tensor out_ids  = torch::empty({B, T_max}, dev_i64);
    torch::Tensor out_mask = torch::empty({B, T_max}, dev_i64);

    const bool can_vec16 =
        (T_min == T_max) &&
        ((T_max & 15) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(d_bytes_ptr) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<std::uintptr_t>(out_ids.data_ptr()) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<std::uintptr_t>(out_mask.data_ptr()) & 15ULL) == 0ULL);

    if (can_vec16) {
      const std::int64_t total_vec = (static_cast<std::int64_t>(B) * T_max) >> 4;
      const int blocks = static_cast<int>((total_vec + LUT_BLOCK - 1) / LUT_BLOCK);
      ascii_lut_1nt_vec16_kernel<<<blocks, LUT_BLOCK, 0, stream>>>(
          d_bytes_ptr,
          lut256_cuda.data_ptr<std::int64_t>(),
          start_lut256_cuda.data_ptr<std::int64_t>(),
          has_start_lut,
          B,
          T_max,
          out_ids.data_ptr<std::int64_t>(),
          out_mask.data_ptr<std::int64_t>());
    } else {
      dim3 grid((T_max + LUT_BLOCK - 1) / LUT_BLOCK, B);
      ascii_lut_1nt_general_kernel<<<grid, LUT_BLOCK, 0, stream>>>(
          d_bytes_ptr,
          d_offs_ptr,
          lut256_cuda.data_ptr<std::int64_t>(),
          start_lut256_cuda.data_ptr<std::int64_t>(),
          has_start_lut,
          pad_id,
          left_pad,
          B,
          T_max,
          out_ids.data_ptr<std::int64_t>(),
          out_mask.data_ptr<std::int64_t>());
    }

    DNATOK_LUT_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
    DNATOK_LUT_CHECK_CUDA(cudaGetLastError());
    return {out_ids, out_mask, true};
  }

  // -------------------------------------------------------------------------
  // Single-Pass Fused CUDA k-mer Encoder (Fixed-Frame & Phase-Shifting!)
  // -------------------------------------------------------------------------
  std::tuple<torch::Tensor, torch::Tensor, bool>
  encode_kmer_py_batch(
      pybind11::sequence               py_seqs,
      int                              k,
      bool                             is_phase_shifting,
      bool                             kmer_lut_complete,
      const std::string&               base5_bytes,
      bool                             replace_invalid_with_n,
      torch::Tensor                    kmer_lut_cuda,
      torch::Tensor                    tail_lut_cuda,
      const std::vector<std::int32_t>& tail_offsets_vec,
      torch::Tensor                    single_base_ids_cuda,
      const std::vector<std::int64_t>& prefix_ids_vec,
      const std::vector<std::int64_t>& suffix_ids_vec,
      std::int64_t                     pad_id,
      bool                             left_pad) {
    c10::cuda::CUDAGuard device_guard(device_id_);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id_).stream();
    auto dev_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_id_);

    if (k < 2 || k > 6 || base5_bytes.size() < 256) {
      return {torch::Tensor(), torch::Tensor(), false};
    }

    const int B = static_cast<int>(pybind11::len(py_seqs));
    if (B == 0) {
      return {torch::empty({0, 0}, dev_i64), torch::empty({0, 0}, dev_i64), true};
    }

    if (static_cast<int>(raw_ptrs_.size()) < B) {
      raw_ptrs_.resize(B);
      raw_lens_.resize(B);
    }

    PyObject* seq_obj = py_seqs.ptr();
    const bool is_fast = PyList_CheckExact(seq_obj) || PyTuple_CheckExact(seq_obj);
    int T_max = 0;
    std::int64_t total_bytes = 0;

    for (int i = 0; i < B; ++i) {
      PyObject* item = is_fast
          ? (PyList_CheckExact(seq_obj) ? PyList_GET_ITEM(seq_obj, i)
                                        : PyTuple_GET_ITEM(seq_obj, i))
          : py_seqs[i].ptr();
      if (!PyUnicode_Check(item) || !PyUnicode_IS_ASCII(item)) {
        return {torch::Tensor(), torch::Tensor(), false};
      }
      const char* p  = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(item));
      const int   sz = static_cast<int>(PyUnicode_GET_LENGTH(item));
      raw_ptrs_[i] = p;
      raw_lens_[i] = static_cast<std::size_t>(sz);
      if (sz > T_max) T_max = sz;
      total_bytes += sz;
    }

    // Build effective 256-entry base5 LUT (0..3=ACGT, 4=N, -1=invalid)
    // Only fold alphabetic IUPAC letters [A-Za-z] to 'N' when replace_invalid_with_n is true;
    // whitespace/control/punctuation bytes stay -1 so upstream tokenizer handles them exactly!
    std::int8_t eff_b5[256];
    std::memcpy(eff_b5, base5_bytes.data(), 256);
    if (replace_invalid_with_n) {
      for (int c = 'A'; c <= 'Z'; ++c) {
        if (eff_b5[c] < 0) eff_b5[c] = 4;
      }
      for (int c = 'a'; c <= 'z'; ++c) {
        if (eff_b5[c] < 0) eff_b5[c] = 4;
      }
    }

    bool has_invalid = false;
    bool has_n       = false;
    {
      pybind11::gil_scoped_release release_gil;
      for (int i = 0; i < B; ++i) {
        const auto* u = reinterpret_cast<const std::uint8_t*>(raw_ptrs_[i]);
        const std::size_t sz = raw_lens_[i];
        std::int8_t min_v = 4;
        std::int8_t max_v = 0;
        for (std::size_t j = 0; j < sz; ++j) {
          const std::int8_t v = eff_b5[u[j]];
          if (v < min_v) min_v = v;
          if (v > max_v) max_v = v;
        }
        if (min_v < 0) {
          has_invalid = true;
          break;
        }
        if (max_v >= 4) {
          has_n = true;
        }
      }
    }

    if (has_invalid) {
      return {torch::Tensor(), torch::Tensor(), false};
    }
    if (!is_phase_shifting && has_n && !kmer_lut_complete) {
      return {torch::Tensor(), torch::Tensor(), false};
    }

    const int pre_n = static_cast<int>(prefix_ids_vec.size());
    const int suf_n = static_cast<int>(suffix_ids_vec.size());
    if (pre_n > 8 || suf_n > 8) {
      return {torch::Tensor(), torch::Tensor(), false};
    }

    std::int32_t tail_offs_arr[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    for (int r = 1; r < k && r < static_cast<int>(tail_offsets_vec.size()); ++r) {
      tail_offs_arr[r] = tail_offsets_vec[r];
    }

    FastLutSlot& slot = ring_[ring_cursor_++ & 3];
    slot.init_event();
    DNATOK_LUT_CHECK_CUDA(cudaEventSynchronize(slot.done_ev));
    slot.ensure_offs(static_cast<std::size_t>(B + 1));
    slot.ensure_bytes(static_cast<std::size_t>(std::max<std::int64_t>(16, total_bytes)));
    // Meta layout in slot.h_meta (int32 units; B_pad aligned to 4 int32 = 16 bytes!):
    //   [0 .. B-1]                : row_tok_lens (B int32)
    //   [B_pad .. B_pad+63]       : eff_b5 (256 int8 = 64 int32)
    //   [B_pad+64 .. B_pad+71]    : tail_offs_arr (8 int32)
    //   [B_pad+72 .. B_pad+87]    : prefix_ids (8 int64 = 16 int32, 16-byte aligned!)
    //   [B_pad+88 .. B_pad+103]   : suffix_ids (8 int64 = 16 int32, 16-byte aligned!)
    //   [B_pad+104]               : d_max_len scalar (1 int32)
    const int B_pad = (B + 3) & ~3;
    const std::size_t meta_i32 = static_cast<std::size_t>(B_pad + 112);
    slot.ensure_meta(meta_i32);

    slot.h_offs[0] = 0;
    for (int i = 0; i < B; ++i) {
      slot.h_offs[i + 1] = slot.h_offs[i] + static_cast<std::int64_t>(raw_lens_[i]);
    }

    {
      pybind11::gil_scoped_release release_gil;
      #ifdef _OPENMP
      const int n_omp = is_integrated_ ? 4 : 8;
      #pragma omp parallel for num_threads(n_omp) if(total_bytes >= 262144 && B >= 8)
      #endif
      for (int i = 0; i < B; ++i) {
        const std::size_t sz = raw_lens_[i];
        if (sz > 0) {
          std::memcpy(slot.h_bytes + slot.h_offs[i], raw_ptrs_[i], sz);
        }
      }
    }

    std::memcpy(slot.h_meta + B_pad, eff_b5, 256);
    std::memcpy(slot.h_meta + B_pad + 64, tail_offs_arr, 8 * sizeof(std::int32_t));
    std::int64_t pre_buf[8] = {0}, suf_buf[8] = {0};
    for (int i = 0; i < pre_n; ++i) pre_buf[i] = prefix_ids_vec[i];
    for (int i = 0; i < suf_n; ++i) suf_buf[i] = suffix_ids_vec[i];
    std::memcpy(slot.h_meta + B_pad + 72, pre_buf, 8 * sizeof(std::int64_t));
    std::memcpy(slot.h_meta + B_pad + 88, suf_buf, 8 * sizeof(std::int64_t));
    slot.h_meta[B_pad + 104] = 0;

    // Fast 0-sync path: Fixed-frame OR Phase-Shifting Pure-ACGT!
    if (!is_phase_shifting || !has_n) {
      int max_tok_cols = 0;
      for (int i = 0; i < B; ++i) {
        const int L = static_cast<int>(raw_lens_[i]);
        const int full_kmers = L / k;
        const int rem = L - full_kmers * k;
        int tail_toks = 0;
        if (rem > 0) {
          tail_toks = (tail_offs_arr[rem] >= 0) ? 1 : rem;
        }
        const int r_toks = pre_n + full_kmers + tail_toks + suf_n;
        slot.h_meta[i] = r_toks;
        if (r_toks > max_tok_cols) max_tok_cols = r_toks;
      }

      if (max_tok_cols == 0) {
        DNATOK_LUT_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
        return {torch::empty({B, 0}, dev_i64), torch::empty({B, 0}, dev_i64), true};
      }

      const std::uint8_t* d_bytes_ptr = slot.d_bytes;
      const std::int64_t* d_offs_ptr  = slot.d_offs;
      const std::int32_t* d_meta_ptr  = slot.d_meta;
      if (!is_integrated_) {
        ensure_discrete_ws(total_bytes, B + 1, static_cast<int>(meta_i32));
        if (total_bytes > 0) {
          DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
              ws_dev_bytes_.data_ptr<std::uint8_t>(), slot.h_bytes,
              static_cast<std::size_t>(total_bytes), cudaMemcpyHostToDevice, stream));
        }
        DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
            ws_dev_offs_.data_ptr<std::int64_t>(), slot.h_offs,
            static_cast<std::size_t>(B + 1) * sizeof(std::int64_t),
            cudaMemcpyHostToDevice, stream));
        DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
            ws_dev_meta_.data_ptr<std::int32_t>(), slot.h_meta,
            meta_i32 * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        d_bytes_ptr = ws_dev_bytes_.data_ptr<std::uint8_t>();
        d_offs_ptr  = ws_dev_offs_.data_ptr<std::int64_t>();
        d_meta_ptr  = ws_dev_meta_.data_ptr<std::int32_t>();
      }

      torch::Tensor out_ids  = torch::empty({B, max_tok_cols}, dev_i64);
      torch::Tensor out_mask = torch::empty({B, max_tok_cols}, dev_i64);

      const std::int64_t* d_tail_ptr =
          (tail_lut_cuda.defined() && tail_lut_cuda.numel() > 0)
              ? tail_lut_cuda.data_ptr<std::int64_t>()
              : kmer_lut_cuda.data_ptr<std::int64_t>();

      dim3 grid((max_tok_cols + LUT_BLOCK - 1) / LUT_BLOCK, B);
      kmer_fixed_or_pure_fused_kernel<<<grid, LUT_BLOCK, 0, stream>>>(
          d_bytes_ptr,
          d_offs_ptr,
          d_meta_ptr,
          reinterpret_cast<const std::int8_t*>(d_meta_ptr + B_pad),
          kmer_lut_cuda.data_ptr<std::int64_t>(),
          d_tail_ptr,
          d_meta_ptr + B_pad + 64,
          single_base_ids_cuda.data_ptr<std::int64_t>(),
          reinterpret_cast<const std::int64_t*>(d_meta_ptr + B_pad + 72),
          pre_n,
          reinterpret_cast<const std::int64_t*>(d_meta_ptr + B_pad + 88),
          suf_n,
          k,
          pad_id,
          left_pad,
          B,
          max_tok_cols,
          out_ids.data_ptr<std::int64_t>(),
          out_mask.data_ptr<std::int64_t>());

      DNATOK_LUT_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
      DNATOK_LUT_CHECK_CUDA(cudaGetLastError());
      return {out_ids, out_mask, true};
    }

    // Exact Co-Scientist Area-3 Phase-Shifting [ACGT]{k}|N Parallel Scan Path!
    const int max_raw_cols = std::max(1, T_max + pre_n + suf_n);
    ensure_phase_ws(B, max_raw_cols, T_max);

    const std::uint8_t* d_bytes_ptr = slot.d_bytes;
    const std::int64_t* d_offs_ptr  = slot.d_offs;
    std::int32_t*       d_meta_ptr  = slot.d_meta;
    if (!is_integrated_) {
      ensure_discrete_ws(total_bytes, B + 1, static_cast<int>(meta_i32));
      if (total_bytes > 0) {
        DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
            ws_dev_bytes_.data_ptr<std::uint8_t>(), slot.h_bytes,
            static_cast<std::size_t>(total_bytes), cudaMemcpyHostToDevice, stream));
      }
      DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
          ws_dev_offs_.data_ptr<std::int64_t>(), slot.h_offs,
          static_cast<std::size_t>(B + 1) * sizeof(std::int64_t),
          cudaMemcpyHostToDevice, stream));
      DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
          ws_dev_meta_.data_ptr<std::int32_t>(), slot.h_meta,
          meta_i32 * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
      d_bytes_ptr = ws_dev_bytes_.data_ptr<std::uint8_t>();
      d_offs_ptr  = ws_dev_offs_.data_ptr<std::int64_t>();
      d_meta_ptr  = ws_dev_meta_.data_ptr<std::int32_t>();
    }

    std::int32_t* d_max_len = d_meta_ptr + B_pad + 104;
    const int raw_stride = static_cast<int>(ws_phase_toks_.size(1));

    if (T_max <= 4096) {
      kmer_phase_shift_sram_kernel<<<B, LUT_BLOCK, 0, stream>>>(
          d_bytes_ptr,
          d_offs_ptr,
          reinterpret_cast<const std::int8_t*>(d_meta_ptr + B_pad),
          kmer_lut_cuda.data_ptr<std::int64_t>(),
          single_base_ids_cuda.data_ptr<std::int64_t>(),
          reinterpret_cast<const std::int64_t*>(d_meta_ptr + B_pad + 72),
          pre_n,
          reinterpret_cast<const std::int64_t*>(d_meta_ptr + B_pad + 88),
          suf_n,
          k,
          raw_stride,
          ws_phase_toks_.data_ptr<std::int64_t>(),
          ws_phase_lens_.data_ptr<std::int32_t>(),
          d_max_len);
    } else {
      const int ws_stride = static_cast<int>(ws_last_n_.size(1));
      kmer_phase_shift_global_kernel<<<B, LUT_BLOCK, 0, stream>>>(
          d_bytes_ptr,
          d_offs_ptr,
          reinterpret_cast<const std::int8_t*>(d_meta_ptr + B_pad),
          kmer_lut_cuda.data_ptr<std::int64_t>(),
          single_base_ids_cuda.data_ptr<std::int64_t>(),
          reinterpret_cast<const std::int64_t*>(d_meta_ptr + B_pad + 72),
          pre_n,
          reinterpret_cast<const std::int64_t*>(d_meta_ptr + B_pad + 88),
          suf_n,
          k,
          ws_stride,
          ws_last_n_.data_ptr<std::int32_t>(),
          ws_next_n_.data_ptr<std::int32_t>(),
          raw_stride,
          ws_phase_toks_.data_ptr<std::int64_t>(),
          ws_phase_lens_.data_ptr<std::int32_t>(),
          d_max_len);
    }

    if (!is_integrated_) {
      DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
          &slot.h_meta[B_pad + 104], d_max_len, sizeof(std::int32_t),
          cudaMemcpyDeviceToHost, stream));
    }
    DNATOK_LUT_CHECK_CUDA(cudaStreamSynchronize(stream));
    const int final_cols = static_cast<int>(slot.h_meta[B_pad + 104]);
    if (final_cols <= 0) {
      DNATOK_LUT_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
      return {torch::empty({B, 0}, dev_i64), torch::empty({B, 0}, dev_i64), true};
    }

    torch::Tensor out_ids  = torch::empty({B, final_cols}, dev_i64);
    torch::Tensor out_mask = torch::empty({B, final_cols}, dev_i64);
    dim3 grid_ep((final_cols + LUT_BLOCK - 1) / LUT_BLOCK, B);
    kmer_pad_mask_epilogue_kernel<<<grid_ep, LUT_BLOCK, 0, stream>>>(
        ws_phase_toks_.data_ptr<std::int64_t>(),
        raw_stride,
        ws_phase_lens_.data_ptr<std::int32_t>(),
        pad_id,
        left_pad,
        B,
        final_cols,
        out_ids.data_ptr<std::int64_t>(),
        out_mask.data_ptr<std::int64_t>());

    DNATOK_LUT_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
    DNATOK_LUT_CHECK_CUDA(cudaGetLastError());
    return {out_ids, out_mask, true};
  }

  // -------------------------------------------------------------------------
  // Layer-0 Fused Byte/String -> ID -> Embedding Gather (__shared__ + __stcs)
  // -------------------------------------------------------------------------
  torch::Tensor fused_embed_1nt_tensor(
      torch::Tensor ascii_2d,
      torch::Tensor lut256_cuda,
      torch::Tensor start_lut256_cuda,
      bool          has_start_lut,
      torch::Tensor embed_weight) {
    c10::cuda::CUDAGuard device_guard(device_id_);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id_).stream();

    if (ascii_2d.dim() != 2 || ascii_2d.scalar_type() != torch::kUInt8) {
      throw std::invalid_argument("ascii_2d must be uint8 [B, T]");
    }
    if (embed_weight.dim() != 2 || !embed_weight.is_cuda()) {
      throw std::invalid_argument("embed_weight must be 2D CUDA tensor [V, D]");
    }
    torch::Tensor emb_c = embed_weight.contiguous();
    torch::Tensor asc_dev =
        ascii_2d.is_cuda()
            ? ascii_2d.contiguous()
            : ascii_2d.to(torch::Device(torch::kCUDA, device_id_), /*non_blocking=*/true).contiguous();

    const int B = static_cast<int>(asc_dev.size(0));
    const int T = static_cast<int>(asc_dev.size(1));
    const int V = static_cast<int>(emb_c.size(0));
    const int D = static_cast<int>(emb_c.size(1));

    torch::Tensor out = torch::empty({B, T, D}, emb_c.options());
    if (B == 0 || T == 0 || D == 0) return out;

    launch_fused_embed_raw(
        asc_dev.data_ptr<std::uint8_t>(),
        lut256_cuda.data_ptr<std::int64_t>(),
        start_lut256_cuda.data_ptr<std::int64_t>(),
        has_start_lut,
        emb_c,
        out,
        B, T, V, D,
        stream);
    return out;
  }

  // Direct zero-copy List[str] -> [B, T, D] fused tokenize + Layer-0 embedding!
  std::pair<torch::Tensor, bool> fused_embed_1nt_py_batch(
      pybind11::sequence py_seqs,
      torch::Tensor      lut256_cuda,
      torch::Tensor      start_lut256_cuda,
      bool               has_start_lut,
      const std::string& trig_mask_bytes,
      torch::Tensor      embed_weight) {
    c10::cuda::CUDAGuard device_guard(device_id_);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id_).stream();

    torch::Tensor emb_c = embed_weight.contiguous();
    const int V = static_cast<int>(emb_c.size(0));
    const int D = static_cast<int>(emb_c.size(1));
    const int B = static_cast<int>(pybind11::len(py_seqs));
    if (B == 0) {
      return {torch::empty({0, 0, D}, emb_c.options()), true};
    }

    if (static_cast<int>(raw_ptrs_.size()) < B) {
      raw_ptrs_.resize(B);
      raw_lens_.resize(B);
    }

    PyObject* seq_obj = py_seqs.ptr();
    const bool is_fast = PyList_CheckExact(seq_obj) || PyTuple_CheckExact(seq_obj);
    int T0 = -1;
    for (int i = 0; i < B; ++i) {
      PyObject* item = is_fast
          ? (PyList_CheckExact(seq_obj) ? PyList_GET_ITEM(seq_obj, i)
                                        : PyTuple_GET_ITEM(seq_obj, i))
          : py_seqs[i].ptr();
      if (!PyUnicode_Check(item) || !PyUnicode_IS_ASCII(item)) {
        return {torch::Tensor(), false};
      }
      const int sz = static_cast<int>(PyUnicode_GET_LENGTH(item));
      if (T0 < 0) T0 = sz;
      else if (sz != T0) return {torch::Tensor(), false};
      raw_ptrs_[i] = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(item));
      raw_lens_[i] = static_cast<std::size_t>(sz);
    }

    if (T0 <= 0) {
      return {torch::empty({B, 0, D}, emb_c.options()), true};
    }

    if (trig_mask_bytes.size() >= 128) {
      const auto* tm = reinterpret_cast<const std::uint8_t*>(trig_mask_bytes.data());
      bool has_any_trig = false;
      for (int c = 0; c < 128; ++c) {
        if (tm[c] != 0) { has_any_trig = true; break; }
      }
      if (has_any_trig) {
        pybind11::gil_scoped_release release_gil;
        for (int i = 0; i < B; ++i) {
          const auto* u = reinterpret_cast<const std::uint8_t*>(raw_ptrs_[i]);
          std::uint8_t acc = 0;
          for (int j = 0; j < T0; ++j) acc |= tm[u[j]];
          if (acc != 0) return {torch::Tensor(), false};
        }
      }
    }

    const std::int64_t total_bytes = static_cast<std::int64_t>(B) * T0;
    FastLutSlot& slot = ring_[ring_cursor_++ & 3];
    slot.init_event();
    DNATOK_LUT_CHECK_CUDA(cudaEventSynchronize(slot.done_ev));
    slot.ensure_bytes(static_cast<std::size_t>(std::max<std::int64_t>(16, total_bytes)));

    {
      pybind11::gil_scoped_release release_gil;
      #ifdef _OPENMP
      const int n_omp = is_integrated_ ? 4 : 8;
      #pragma omp parallel for num_threads(n_omp) if(total_bytes >= 262144 && B >= 8)
      #endif
      for (int i = 0; i < B; ++i) {
        std::memcpy(slot.h_bytes + static_cast<std::size_t>(i) * T0, raw_ptrs_[i], T0);
      }
    }

    const std::uint8_t* d_bytes_ptr = slot.d_bytes;
    if (!is_integrated_) {
      ensure_discrete_ws(total_bytes, 1, 0);
      DNATOK_LUT_CHECK_CUDA(cudaMemcpyAsync(
          ws_dev_bytes_.data_ptr<std::uint8_t>(), slot.h_bytes,
          static_cast<std::size_t>(total_bytes), cudaMemcpyHostToDevice, stream));
      d_bytes_ptr = ws_dev_bytes_.data_ptr<std::uint8_t>();
    }

    torch::Tensor out = torch::empty({B, T0, D}, emb_c.options());
    launch_fused_embed_raw(
        d_bytes_ptr,
        lut256_cuda.data_ptr<std::int64_t>(),
        start_lut256_cuda.data_ptr<std::int64_t>(),
        has_start_lut,
        emb_c,
        out,
        B, T0, V, D,
        stream);
    DNATOK_LUT_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
    return {out, true};
  }

private:
  void launch_fused_embed_raw(
      const std::uint8_t* d_ascii,
      const std::int64_t* d_lut,
      const std::int64_t* d_start_lut,
      bool                has_start_lut,
      const torch::Tensor& emb_c,
      torch::Tensor&       out,
      int B, int T, int V, int D,
      cudaStream_t stream) {
    const int elem_bytes = static_cast<int>(emb_c.element_size());
    const int row_bytes  = D * elem_bytes;
    const bool vec16_ok  =
        ((row_bytes & 15) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(emb_c.data_ptr()) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<std::uintptr_t>(out.data_ptr()) & 15ULL) == 0ULL);

    const std::int64_t total_toks = static_cast<std::int64_t>(B) * T;
    constexpr int WARPS_PER_BLOCK = LUT_BLOCK >> 5;  // 8 tokens per CTA
    const int blocks = static_cast<int>((total_toks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    if (vec16_ok) {
      const int D_u4 = row_bytes >> 4;
      const std::size_t emb_bytes = static_cast<std::size_t>(V) * row_bytes;
      const bool use_smem = (emb_bytes <= 32768);
      const int smem_bytes = use_smem ? static_cast<int>(emb_bytes) : 0;
      fused_tokenize_embed_vec16_kernel<<<blocks, LUT_BLOCK, smem_bytes, stream>>>(
          d_ascii,
          d_lut,
          d_start_lut,
          has_start_lut,
          reinterpret_cast<const uint4*>(emb_c.data_ptr()),
          reinterpret_cast<uint4*>(out.data_ptr()),
          B, T, V, D_u4,
          use_smem);
    } else if (elem_bytes == 4) {
      fused_tokenize_embed_scalar_kernel<std::uint32_t><<<blocks, LUT_BLOCK, 0, stream>>>(
          d_ascii, d_lut, d_start_lut, has_start_lut,
          reinterpret_cast<const std::uint32_t*>(emb_c.data_ptr()),
          reinterpret_cast<std::uint32_t*>(out.data_ptr()),
          B, T, V, D);
    } else if (elem_bytes == 2) {
      fused_tokenize_embed_scalar_kernel<std::uint16_t><<<blocks, LUT_BLOCK, 0, stream>>>(
          d_ascii, d_lut, d_start_lut, has_start_lut,
          reinterpret_cast<const std::uint16_t*>(emb_c.data_ptr()),
          reinterpret_cast<std::uint16_t*>(out.data_ptr()),
          B, T, V, D);
    } else {
      throw std::invalid_argument("Unsupported embed_weight element_size (expected 2 or 4 bytes)");
    }
    DNATOK_LUT_CHECK_CUDA(cudaGetLastError());
  }

  void ensure_discrete_ws(std::int64_t need_bytes, int need_offs, int need_meta) {
    auto u8_opts  = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_id_);
    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_id_);
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id_);
    const std::int64_t nb = std::max<std::int64_t>(16, need_bytes);
    if (!ws_dev_bytes_.defined() || ws_dev_bytes_.size(0) < nb) {
      ws_dev_bytes_ = torch::empty({nb}, u8_opts);
    }
    if (need_offs > 0 && (!ws_dev_offs_.defined() || ws_dev_offs_.size(0) < need_offs)) {
      ws_dev_offs_ = torch::empty({need_offs}, i64_opts);
    }
    if (need_meta > 0 && (!ws_dev_meta_.defined() || ws_dev_meta_.size(0) < need_meta)) {
      ws_dev_meta_ = torch::empty({need_meta}, i32_opts);
    }
  }

  void ensure_phase_ws(int B, int max_raw_cols, int T_max) {
    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_id_);
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id_);
    if (!ws_phase_toks_.defined() ||
        ws_phase_toks_.size(0) < B ||
        ws_phase_toks_.size(1) < max_raw_cols) {
      const int Bh = std::max(B, ws_phase_toks_.defined() ? static_cast<int>(ws_phase_toks_.size(0)) : 0);
      const int Ch = std::max(max_raw_cols, ws_phase_toks_.defined() ? static_cast<int>(ws_phase_toks_.size(1)) : 0);
      ws_phase_toks_ = torch::empty({Bh, Ch}, i64_opts);
    }
    if (!ws_phase_lens_.defined() || ws_phase_lens_.size(0) < B) {
      ws_phase_lens_ = torch::empty({std::max(B, 64)}, i32_opts);
    }
    if (T_max > 4096) {
      if (!ws_last_n_.defined() || ws_last_n_.size(0) < B || ws_last_n_.size(1) < T_max) {
        ws_last_n_ = torch::empty({B, T_max}, i32_opts);
        ws_next_n_ = torch::empty({B, T_max}, i32_opts);
      }
    }
  }

  int           device_id_     = 0;
  bool          is_integrated_ = false;
  FastLutSlot   ring_[4];
  std::uint64_t ring_cursor_   = 0;

  std::vector<const char*> raw_ptrs_;
  std::vector<std::size_t> raw_lens_;

  torch::Tensor ws_dev_bytes_;
  torch::Tensor ws_dev_offs_;
  torch::Tensor ws_dev_meta_;

  torch::Tensor ws_phase_toks_;
  torch::Tensor ws_phase_lens_;
  torch::Tensor ws_last_n_;
  torch::Tensor ws_next_n_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "DNAtok v2.2 zero-copy 1-nt LUT, single-pass fixed/phase-shifting k-mer, and Layer-0 __shared__ + __stcs embed";
  pybind11::class_<DNATokFastLUT>(m, "DNATokFastLUT")
      .def(pybind11::init<>())
      .def("encode_1nt_py_batch", &DNATokFastLUT::encode_1nt_py_batch,
           pybind11::arg("py_seqs"),
           pybind11::arg("lut256_cuda"),
           pybind11::arg("start_lut256_cuda"),
           pybind11::arg("has_start_lut"),
           pybind11::arg("trig_mask_bytes"),
           pybind11::arg("pad_id"),
           pybind11::arg("left_pad"))
      .def("encode_kmer_py_batch", &DNATokFastLUT::encode_kmer_py_batch,
           pybind11::arg("py_seqs"),
           pybind11::arg("k"),
           pybind11::arg("is_phase_shifting"),
           pybind11::arg("kmer_lut_complete"),
           pybind11::arg("base5_bytes"),
           pybind11::arg("replace_invalid_with_n"),
           pybind11::arg("kmer_lut_cuda"),
           pybind11::arg("tail_lut_cuda"),
           pybind11::arg("tail_offsets_vec"),
           pybind11::arg("single_base_ids_cuda"),
           pybind11::arg("prefix_ids_vec"),
           pybind11::arg("suffix_ids_vec"),
           pybind11::arg("pad_id"),
           pybind11::arg("left_pad"))
      .def("fused_embed_1nt_tensor", &DNATokFastLUT::fused_embed_1nt_tensor,
           pybind11::arg("ascii_2d"),
           pybind11::arg("lut256_cuda"),
           pybind11::arg("start_lut256_cuda"),
           pybind11::arg("has_start_lut"),
           pybind11::arg("embed_weight"))
      .def("fused_embed_1nt_py_batch", &DNATokFastLUT::fused_embed_1nt_py_batch,
           pybind11::arg("py_seqs"),
           pybind11::arg("lut256_cuda"),
           pybind11::arg("start_lut256_cuda"),
           pybind11::arg("has_start_lut"),
           pybind11::arg("trig_mask_bytes"),
           pybind11::arg("embed_weight"));
}
