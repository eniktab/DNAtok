// dnatok_bpe.cu — DNAtok GPU-native exact BPE engine (Warp-Halo + C++ Zero-Copy + Bit-7 Barriers).
//
// Zero external dependencies beyond PyTorch + standard CUDA 12/13 toolkit (<cub/cub.cuh>).
// Implements 100% bit-identical priority-order BPE with:
//   1. C++17 PyUnicode_IS_ASCII zero-copy staging + ordered normalizer replay +
//      Bit-7 in-band pre-tokenization barrier fusion (0 extra DRAM bytes, solving
//      Whitespace, WhitespaceSplit, and Split(Removed/Isolated) in one GPU launch).
//   2. Flat L2-resident 8-byte (V <= 65,535) and 16-byte 128-bit LDG (V > 65,535)
//      Fibonacci open-addressed merge hash tables.
//   3. Unified Warp-Cooperative Halo-Chunk & Short-Read BPE (1 warp = 32 threads
//      per read L <= 256 or per overlapping window W=192, H=32 / W=128, H=64,
//      pad_idx(i) = i + (i >> 3) zero-bank-conflict SRAM, __syncwarp(), and exact
//      2-ballot inclusive-reset homopolymer parity carry) with dynamic warps_per_cta
//      saturating 48 to 160+ SMs even at B = 1.
//   4. Zero-host-sync on-device Phase-2 gap reconciliation (*d_gap_seq_count == 0
//      early exit in ~1.5 us; automatic adjacent-gap merging in global DLL workspace)
//      + single-kernel fused vocabulary remap, padding, and int64 attention_mask.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <Python.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

#define DNATOK_CHECK_CUDA(call)                                                \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      throw std::runtime_error(std::string("CUDA error: ") +                   \
                               cudaGetErrorString(err__) + " (at " #call ")"); \
    }                                                                          \
  } while (0)

constexpr int DNATOK_BLOCK_SIZE = 256;
static_assert((DNATOK_BLOCK_SIZE & (DNATOK_BLOCK_SIZE - 1)) == 0 &&
                  DNATOK_BLOCK_SIZE >= 32,
              "DNATOK_BLOCK_SIZE must be a power of two >= 32");

constexpr std::int16_t  NIL16       = -1;
constexpr std::int16_t  DEAD16      = -2;
constexpr std::uint16_t NO_MERGE16  = 0xFFFFu;

constexpr std::int32_t  NIL32       = -1;
constexpr std::int32_t  DEAD32      = -2;
constexpr std::uint32_t NO_MERGE32  = 0x7FFFFFFFu;

constexpr std::uint64_t EMPTY_SLOT64 = 0xFFFFFFFFFFFFFFFFULL;

struct alignas(16) MergeSlot128 {
  std::uint64_t key;
  std::uint64_t val;
};

struct SubstrSlot {
  std::uint64_t hash;
  std::uint32_t pool_off;
  std::uint32_t tok_id;
  std::uint16_t len;
  std::uint16_t pad_;
};

// Pre-tokenizer barrier modes
enum PretokMode : int {
  PRETOK_NONE            = 0,
  PRETOK_WHITESPACE      = 1,  // \w+ | [^\w\s]+  (ASCII \w = [A-Za-z0-9_])
  PRETOK_WHITESPACE_SPL  = 2,  // split on ASCII whitespace
  PRETOK_SPLIT_REMOVED   = 3,  // single-byte delimiter removed
  PRETOK_SPLIT_ISOLATED  = 4   // single-byte delimiter isolated (e.g. '-')
};

// Ordered normalizer step opcodes
enum NormOpType : int {
  NORM_STRIP         = 1,
  NORM_LOWERCASE     = 2,
  NORM_UPPERCASE     = 3,
  NORM_PREPEND       = 4,
  NORM_REPLACE_STR   = 5,
  NORM_REPLACE_N_RUN = 6,
  NORM_REGEX_CARET   = 7
};

struct NormOp {
  int         type       = 0;
  bool        strip_l    = false;
  bool        strip_r    = false;
  int         min_n      = 10;
  std::string pat;
  std::string content;
};

__host__ __device__ __forceinline__ bool is_ascii_ws(std::uint8_t b) {
  return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f';
}

__host__ __device__ __forceinline__ bool is_ascii_word(std::uint8_t b) {
  return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') ||
         (b >= '0' && b <= '9') || (b == '_');
}

__host__ __device__ __forceinline__ std::uint64_t fnv1a_64_masked(
    const std::uint8_t* data, int len, bool mask_bit7) {
  std::uint64_t h = 14695981039346656037ULL;
  for (int i = 0; i < len; ++i) {
    const std::uint8_t c = mask_bit7 ? (data[i] & 0x7Fu) : data[i];
    h ^= static_cast<std::uint64_t>(c);
    h *= 1099511628211ULL;
  }
  if (h == 0xFFFFFFFFFFFFFFFFULL) h = 0xFFFFFFFFFFFFFFFEULL;
  return h;
}

__device__ __forceinline__ void lookup_pair_compact(
    const std::uint64_t* __restrict__ table,
    std::uint32_t shift,
    std::uint32_t mask,
    std::uint16_t a,
    std::uint16_t b,
    std::uint16_t& out_rank,
    std::uint16_t& out_new_tok) {
  const std::uint32_t k =
      (static_cast<std::uint32_t>(a) << 16) | static_cast<std::uint32_t>(b);
  std::uint32_t slot = ((k ^ (k >> 16)) * 2654435769u) >> shift;
  while (true) {
    const std::uint64_t entry = __ldg(&table[slot]);
    const std::uint32_t ek    = static_cast<std::uint32_t>(entry >> 32);
    if (ek == k) {
      const std::uint32_t ev = static_cast<std::uint32_t>(entry & 0xFFFFFFFFu);
      out_rank    = static_cast<std::uint16_t>(ev >> 16);
      out_new_tok = static_cast<std::uint16_t>(ev & 0xFFFFu);
      return;
    }
    if (ek == 0xFFFFFFFFu) {
      out_rank    = NO_MERGE16;
      out_new_tok = 0u;
      return;
    }
    slot = (slot + 1u) & mask;
  }
}

__device__ __forceinline__ void lookup_pair_wide(
    const MergeSlot128* __restrict__ table,
    std::uint32_t shift,
    std::uint32_t mask,
    std::int32_t a,
    std::int32_t b,
    std::uint32_t& out_rank,
    std::int32_t& out_new_tok) {
  const std::uint64_t k =
      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
      static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
  std::uint64_t mix = k ^ (k >> 33);
  mix *= 0xff51afd7ed558ccdULL;
  mix ^= (mix >> 33);
  std::uint32_t slot = static_cast<std::uint32_t>(mix >> shift);
  while (true) {
    // Coalesced 128-bit read-only cache load (LDG.E.128)
    const uint4 raw128 = __ldg(reinterpret_cast<const uint4*>(&table[slot]));
    const std::uint64_t ek =
        static_cast<std::uint64_t>(raw128.x) |
        (static_cast<std::uint64_t>(raw128.y) << 32);
    if (ek == k) {
      const std::uint64_t ev =
          static_cast<std::uint64_t>(raw128.z) |
          (static_cast<std::uint64_t>(raw128.w) << 32);
      out_rank    = static_cast<std::uint32_t>(ev >> 32);
      out_new_tok = static_cast<std::int32_t>(ev & 0xFFFFFFFFu);
      return;
    }
    if (ek == 0xFFFFFFFFFFFFFFFFULL) {
      out_rank    = NO_MERGE32;
      out_new_tok = 0;
      return;
    }
    slot = (slot + 1u) & mask;
  }
}

__device__ __forceinline__ int lookup_substr_id(
    const SubstrSlot* __restrict__ str_table,
    std::uint32_t str_shift,
    std::uint32_t str_mask,
    const std::uint8_t* __restrict__ str_pool,
    const std::uint8_t* __restrict__ needle,
    int len,
    bool has_barriers) {
  if (has_barriers) {
    // Any internal right-barrier inside needle[0 .. len-2] forbids needle as a single token!
    for (int i = 0; i < len - 1; ++i) {
      if ((needle[i] & 0x80u) != 0u) return -1;
    }
  }
  const std::uint64_t h = fnv1a_64_masked(needle, len, has_barriers);
  std::uint32_t slot =
      static_cast<std::uint32_t>((h * 11400714819323198485ULL) >> str_shift);
  while (true) {
    const std::uint64_t sh = __ldg(&str_table[slot].hash);
    if (sh == 0xFFFFFFFFFFFFFFFFULL) return -1;
    if (sh == h) {
      const std::uint16_t slen = __ldg(&str_table[slot].len);
      if (static_cast<int>(slen) == len) {
        const std::uint32_t off = __ldg(&str_table[slot].pool_off);
        bool match = true;
        for (int i = 0; i < len; ++i) {
          const std::uint8_t nb = has_barriers ? (needle[i] & 0x7Fu) : needle[i];
          if (__ldg(&str_pool[off + i]) != nb) {
            match = false;
            break;
          }
        }
        if (match) return static_cast<int>(__ldg(&str_table[slot].tok_id));
      }
    }
    slot = (slot + 1u) & str_mask;
  }
}

// 3-bit associative wavefront monoid (f<<2)|(v<<1)|x (Co-Scientist Section 1.3):
//   x (bit 0): XOR parity since segment reset (1 = even 0-based offset 0, 2, 4, ...)
//   v (bit 1): start_ok flag propagated from run start i_0 (1 iff rk[i_0] < r_{pv[i_0]})
//   f (bit 2): segment-reset flag (1 iff a reset occurred)
// Dead slots emit identity 0u (f=0, v=0, x=0).
struct WavefrontMonoidOp {
  __device__ __forceinline__ std::uint32_t operator()(
      std::uint32_t a, std::uint32_t b) const {
    return (b & 4u) ? b : ((a & 6u) | ((a ^ b) & 1u));
  }
};

struct SegParityOp {
  __device__ __forceinline__ std::uint32_t operator()(
      std::uint32_t a, std::uint32_t b) const {
    const std::uint32_t r1 = (a >> 1) & 1u;
    const std::uint32_t p1 = a & 1u;
    const std::uint32_t r2 = (b >> 1) & 1u;
    const std::uint32_t p2 = b & 1u;
    const std::uint32_t r  = r1 | r2;
    const std::uint32_t p  = r2 ? p2 : (p1 ^ p2);
    return (r << 1) | p;
  }
};

__device__ __forceinline__ int block_min_reduce(int local_min, int* sh_warp_min) {
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  int v = local_min;
  v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  if (lane == 0) sh_warp_min[wid] = v;
  __syncthreads();

  int wv = (tid < (DNATOK_BLOCK_SIZE >> 5)) ? sh_warp_min[tid] : 0x7FFFFFFF;
  if (wid == 0) {
    wv = min(wv, __shfl_xor_sync(0xFFFFFFFFu, wv, 4));
    wv = min(wv, __shfl_xor_sync(0xFFFFFFFFu, wv, 2));
    wv = min(wv, __shfl_xor_sync(0xFFFFFFFFu, wv, 1));
    if (lane == 0) sh_warp_min[0] = wv;
  }
  __syncthreads();
  return sh_warp_min[0];
}

__device__ __forceinline__ void block_min2_reduce(
    int local_min, int local_hdyn, int* sh_warp_buf, int& out_min, int& out_hdyn) {
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  int v0 = local_min;
  int v1 = local_hdyn;
  #pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    v0 = min(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, d));
    v1 = min(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, d));
  }
  if (lane == 0) {
    sh_warp_buf[wid]     = v0;
    sh_warp_buf[wid + 8] = v1;
  }
  __syncthreads();

  if (wid == 0) {
    int w0 = (lane < (DNATOK_BLOCK_SIZE >> 5)) ? sh_warp_buf[lane]     : 0x7FFFFFFF;
    int w1 = (lane < (DNATOK_BLOCK_SIZE >> 5)) ? sh_warp_buf[lane + 8] : 0x7FFFFFFF;
    #pragma unroll
    for (int d = 4; d >= 1; d >>= 1) {
      w0 = min(w0, __shfl_xor_sync(0xFFFFFFFFu, w0, d));
      w1 = min(w1, __shfl_xor_sync(0xFFFFFFFFu, w1, d));
    }
    if (lane == 0) {
      sh_warp_buf[0] = w0;
      sh_warp_buf[8] = w1;
    }
  }
  __syncthreads();
  out_min  = sh_warp_buf[0];
  out_hdyn = sh_warp_buf[8];
}

// Bank-conflict-free padded index for 32-lane x IPT warp SRAM (stride IPT+1, odd -> gcd(IPT+1,32)=1)
template <int IPT_SHIFT = 3>
__device__ __forceinline__ int warp_pad_idx(int logical_i) {
  return logical_i + (logical_i >> IPT_SHIFT);
}

// ---------------------------------------------------------------------------
// Unified Multi-Width Warp-Wavefront BPE Kernel (1 Warp = 32 Threads, IPT in {8, 16, 32})
// Combines:
//   - Active-Window Dynamic Causal Horizon (H_dyn = min_{active p} min_use[nt[p]])
//   - O(1) 3-Ballot (x, v, f) Unified Strict-Local-Min + Homopolymer + Barrier Rule
//   - 16x16 Shared-Memory Wave-0 Dimer Seed LUT (0 L2 hash probes on Wave 0!)
//   - Zero-Spill Bit-Packed uint32_t Register Masks (0 local arrays even at IPT=32 / L=1,024!)
// ---------------------------------------------------------------------------

template <bool IS_HALO, int PAD_W>
struct WarpEbStorage {};

template <int PAD_W>
struct WarpEbStorage<true, PAD_W> {
  std::uint16_t eb[PAD_W];
};

template <typename TokT, typename RankT, bool COMPACT, bool IS_HALO, int PAD_W = 288>
struct WarpBpeSmem : WarpEbStorage<IS_HALO, PAD_W> {
  TokT          tk[PAD_W];
  RankT         rk[PAD_W];
  TokT          nt[PAD_W];
  std::int16_t  nx[PAD_W];
  std::int16_t  pv[PAD_W];
  std::uint8_t  flg[PAD_W];  // bit 0: fired, bit 1: right-hand barrier (br)
  int           head;
  int           tail;
  int           left_open;
  int           right_open;
};

template <typename TokT, typename RankT, bool COMPACT, bool IS_HALO, int IPT = 8, int IPT_SHIFT = 3>
__global__ void bpe_warp_unified_kernel(
    const std::uint64_t* __restrict__ d_compact_table,
    const MergeSlot128* __restrict__  d_wide_table,
    std::uint32_t                     table_shift,
    std::uint32_t                     table_mask,
    const std::uint32_t* __restrict__ d_sym_bits,
    const std::uint32_t* __restrict__ d_rule_ab_compact,
    const std::uint64_t* __restrict__ d_rule_ab_wide,
    const RankT* __restrict__         d_min_right_rule,
    const RankT* __restrict__         d_min_left_rule,
    const RankT* __restrict__         d_min_use_tok,
    const std::uint8_t* __restrict__  d_seed_code,
    const std::uint64_t* __restrict__ d_seed_lut64,
    const SubstrSlot* __restrict__    d_str_table,
    std::uint32_t                     str_shift,
    std::uint32_t                     str_mask,
    const std::uint8_t* __restrict__  d_str_pool,
    int                               max_tok_len,
    const std::uint8_t* __restrict__  d_bytes,
    const std::int64_t* __restrict__  d_byte_offsets,
    const TokT* __restrict__          d_byte_to_id,
    bool                              has_barriers,
    int                               num_work_units,
    const std::int32_t* __restrict__  d_chunk_seq,
    const std::int32_t* __restrict__  d_chunk_Lm,
    const std::int32_t* __restrict__  d_chunk_Rm,
    std::int32_t* __restrict__        d_chunk_sb,
    std::int32_t* __restrict__        d_chunk_eb,
    std::int32_t* __restrict__        d_chunk_toks,
    std::int32_t* __restrict__        d_chunk_counts,
    std::int32_t                      chunk_stride,
    std::int32_t* __restrict__        d_out_tokens,
    std::int32_t* __restrict__        d_out_lengths,
    std::int32_t                      out_stride,
    std::int32_t* __restrict__        d_batch_max_len,
    bool                              zero_tail) {
  static_assert(IPT <= 32 && (1 << IPT_SHIFT) == IPT, "IPT must be <= 32 power of 2");
  constexpr int MAX_W = 32 * IPT;
  constexpr int PAD_W = 32 * (IPT + 1);
  constexpr RankT NO_MRG = COMPACT ? static_cast<RankT>(NO_MERGE16)
                                   : static_cast<RankT>(NO_MERGE32);
  constexpr int NO_MRG_INT = COMPACT ? static_cast<int>(NO_MERGE16)
                                     : static_cast<int>(NO_MERGE32);

  __shared__ std::uint8_t  sh_seed_code[256];
  __shared__ std::uint64_t sh_seed_lut[256];
  for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
    sh_seed_code[idx] = d_seed_code[idx];
    sh_seed_lut[idx]  = d_seed_lut64[idx];
  }
  __syncthreads();

  extern __shared__ std::uint8_t raw_smem[];
  using SmemT = WarpBpeSmem<TokT, RankT, COMPACT, IS_HALO, PAD_W>;
  SmemT* warp_smem_all = reinterpret_cast<SmemT*>(raw_smem);

  const int lane     = threadIdx.x & 31;
  const int wid      = threadIdx.x >> 5;
  const int warps_pb = blockDim.x >> 5;
  const int unit_id  = blockIdx.x * warps_pb + wid;
  if (unit_id >= num_work_units) return;

  SmemT& ws = warp_smem_all[wid];

  int seq_id = unit_id;
  int Lm     = 0;
  int Rm     = 0;
  int L      = 0;
  std::int64_t seq_start = 0;

  if constexpr (IS_HALO) {
    seq_id    = d_chunk_seq[unit_id];
    seq_start = d_byte_offsets[seq_id];
    L         = static_cast<int>(d_byte_offsets[seq_id + 1] - seq_start);
    Lm        = d_chunk_Lm[unit_id];
    Rm        = d_chunk_Rm[unit_id];
  } else {
    seq_start = d_byte_offsets[seq_id];
    L         = static_cast<int>(d_byte_offsets[seq_id + 1] - seq_start);
    Lm        = 0;
    Rm        = L;
  }

  const int n = Rm - Lm;
  if (n <= 0 || n > MAX_W) {
    if constexpr (IS_HALO) {
      if (lane == 0) d_chunk_counts[unit_id] = 0;
    } else {
      std::int32_t* row_out = d_out_tokens + static_cast<std::size_t>(seq_id) * out_stride;
      if (n <= 0) {
        if (zero_tail) {
          for (int c = lane; c < out_stride; c += 32) row_out[c] = 0;
        }
        if (lane == 0) d_out_lengths[seq_id] = 0;
      } else {
        if (lane == 0) d_out_lengths[seq_id] = -1;
      }
    }
    return;
  }

  const std::uint8_t* seq_bytes = d_bytes + seq_start;
  const int base_idx = lane << IPT_SHIFT;
  std::uint32_t alive_mask = 0u;

  for (int j = 0; j < IPT; ++j) {
    const int i  = base_idx + j;
    const int si = warp_pad_idx<IPT_SHIFT>(i);
    if (i < n) {
      const std::uint8_t raw = seq_bytes[Lm + i];
      const std::uint8_t ch  = has_barriers ? (raw & 0x7Fu) : raw;
      const std::uint8_t brv = has_barriers ? ((raw >> 7) & 1u) : 0u;
      ws.tk[si]  = d_byte_to_id[ch];
      if constexpr (IS_HALO) ws.eb[si] = static_cast<std::uint16_t>(i + 1);
      ws.nx[si]  = (i < n - 1) ? static_cast<std::int16_t>(i + 1) : NIL16;
      ws.pv[si]  = (i > 0)     ? static_cast<std::int16_t>(i - 1) : NIL16;
      ws.flg[si] = static_cast<std::uint8_t>(brv << 1);
      alive_mask |= (1u << j);
    } else {
      ws.nx[si]  = DEAD16;
      ws.rk[si]  = NO_MRG;
      ws.flg[si] = 0u;
    }
  }
  if (lane == 0) {
    ws.head = 0;
    ws.tail = n - 1;
    if constexpr (IS_HALO) {
      ws.left_open  = (Lm > 0 && !(has_barriers && ((seq_bytes[Lm - 1] & 0x80u) != 0u))) ? 1 : 0;
      ws.right_open = (Rm < L && !(has_barriers && ((seq_bytes[Rm - 1] & 0x80u) != 0u))) ? 1 : 0;
    } else {
      ws.left_open  = 0;
      ws.right_open = 0;
    }
  }
  __syncwarp(0xFFFFFFFFu);

  auto do_lookup = [&](TokT a, TokT b, RankT& rk_out, TokT& nt_out) {
    if constexpr (COMPACT) {
      std::uint16_t r16, n16;
      lookup_pair_compact(d_compact_table, table_shift, table_mask,
                          static_cast<std::uint16_t>(a),
                          static_cast<std::uint16_t>(b), r16, n16);
      rk_out = static_cast<RankT>(r16);
      nt_out = static_cast<TokT>(n16);
    } else {
      std::uint32_t r32;
      std::int32_t  n32;
      lookup_pair_wide(d_wide_table, table_shift, table_mask,
                       static_cast<std::int32_t>(a),
                       static_cast<std::int32_t>(b), r32, n32);
      rk_out = static_cast<RankT>(r32);
      nt_out = static_cast<TokT>(n32);
    }
  };

  // Wave-0 Dimer Initialization via 16x16 __shared__ Seed LUT (0 L2 hash probes on DNA dimers!)
  for (int j = 0; j < IPT; ++j) {
    const int i = base_idx + j;
    if (i < n) {
      const int si = warp_pad_idx<IPT_SHIFT>(i);
      if (i < n - 1 && ((ws.flg[si] & 2u) == 0u)) {
        const std::uint8_t ch0 = has_barriers ? (seq_bytes[Lm + i] & 0x7Fu)     : seq_bytes[Lm + i];
        const std::uint8_t ch1 = has_barriers ? (seq_bytes[Lm + i + 1] & 0x7Fu) : seq_bytes[Lm + i + 1];
        const std::uint8_t c0  = sh_seed_code[ch0];
        const std::uint8_t c1  = sh_seed_code[ch1];
        if (c0 < 15u && c1 < 15u) {
          const std::uint64_t sv  = sh_seed_lut[(static_cast<int>(c0) << 4) | static_cast<int>(c1)];
          const std::uint32_t srk = static_cast<std::uint32_t>(sv >> 32);
          if (srk == NO_MERGE32) {
            ws.rk[si] = NO_MRG;
            ws.nt[si] = static_cast<TokT>(0);
          } else {
            ws.rk[si] = static_cast<RankT>(srk);
            ws.nt[si] = static_cast<TokT>(static_cast<std::int32_t>(sv & 0xFFFFFFFFu));
          }
        } else {
          RankT rk_v;
          TokT  nt_v;
          do_lookup(ws.tk[si], ws.tk[warp_pad_idx<IPT_SHIFT>(i + 1)], rk_v, nt_v);
          ws.rk[si] = rk_v;
          ws.nt[si] = nt_v;
        }
      } else {
        ws.rk[si] = NO_MRG;
        ws.nt[si] = static_cast<TokT>(0);
      }
    }
  }
  __syncwarp(0xFFFFFFFFu);

  while (ws.head >= 0) {
    // 1. Joint register-masked (r_min, H_dyn) reduction across live slots
    int my_min  = NO_MRG_INT;
    int my_hdyn = NO_MRG_INT;
    std::uint32_t m_iter = alive_mask;
    while (m_iter != 0u) {
      const int j  = __ffs(m_iter) - 1;
      m_iter &= (m_iter - 1u);
      const int si = warp_pad_idx<IPT_SHIFT>(base_idx + j);
      if (ws.nx[si] != DEAD16) {
        const int rv = static_cast<int>(ws.rk[si]);
        if (rv < NO_MRG_INT) {
          if (rv < my_min) my_min = rv;
          const int mu = static_cast<int>(__ldg(&d_min_use_tok[ws.nt[si]]));
          if (mu < my_hdyn) my_hdyn = mu;
        }
      } else {
        alive_mask &= ~(1u << j);
      }
    }

    int best_int = my_min;
    int hdyn_int = my_hdyn;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      best_int = min(best_int, __shfl_xor_sync(0xFFFFFFFFu, best_int, d));
      hdyn_int = min(hdyn_int, __shfl_xor_sync(0xFFFFFFFFu, hdyn_int, d));
    }

    int H_cand = (best_int < NO_MRG_INT)
                     ? ((hdyn_int <= best_int) ? (best_int + 1) : hdyn_int)
                     : NO_MRG_INT;
    int H_lim = H_cand;

    if constexpr (IS_HALO) {
      int local_p = NO_MRG_INT;
      const int sub_lane = lane & 15;
      if (lane < 16) {
        const int h_idx = ws.head;
        if (ws.left_open && h_idx >= 0) {
          const int tL = Lm + h_idx;
          const bool bar_l = has_barriers && tL > 0 && ((seq_bytes[tL - 1] & 0x80u) != 0u);
          if (!bar_l && tL > 0) {
            const TokT h_tok = ws.tk[warp_pad_idx<IPT_SHIFT>(h_idx)];
            if (static_cast<int>(__ldg(&d_min_right_rule[h_tok])) < H_cand) {
              const int max_l = min(tL, max_tok_len);
              for (int l = sub_lane + 1; l <= max_l; l += 16) {
                const int uid = lookup_substr_id(
                    d_str_table, str_shift, str_mask, d_str_pool,
                    seq_bytes + (tL - l), l, has_barriers);
                if (uid >= 0) {
                  RankT rk_v;
                  TokT  nt_v;
                  do_lookup(static_cast<TokT>(uid), h_tok, rk_v, nt_v);
                  if (static_cast<int>(rk_v) < local_p) local_p = static_cast<int>(rk_v);
                }
              }
            }
          }
        }
      } else {
        const int t_idx = ws.tail;
        if (ws.right_open && t_idx >= 0) {
          const int t_si = warp_pad_idx<IPT_SHIFT>(t_idx);
          const int tR = Lm + static_cast<int>(ws.eb[t_si]);
          const bool bar_r = ((ws.flg[t_si] & 2u) != 0u) ||
                             (has_barriers && tR > 0 && ((seq_bytes[tR - 1] & 0x80u) != 0u));
          if (!bar_r && tR < L) {
            const TokT t_tok = ws.tk[t_si];
            if (static_cast<int>(__ldg(&d_min_left_rule[t_tok])) < H_cand) {
              const int max_l = min(L - tR, max_tok_len);
              for (int l = sub_lane + 1; l <= max_l; l += 16) {
                const int vid = lookup_substr_id(
                    d_str_table, str_shift, str_mask, d_str_pool,
                    seq_bytes + tR, l, has_barriers);
                if (vid >= 0) {
                  RankT rk_v;
                  TokT  nt_v;
                  do_lookup(t_tok, static_cast<TokT>(vid), rk_v, nt_v);
                  if (static_cast<int>(rk_v) < local_p) local_p = static_cast<int>(rk_v);
                }
              }
            }
          }
        }
      }
      #pragma unroll
      for (int d = 8; d >= 1; d >>= 1) {
        local_p = min(local_p, __shfl_xor_sync(0xFFFFFFFFu, local_p, d));
      }
      const int rL   = __shfl_sync(0xFFFFFFFFu, local_p, 0);
      const int rR   = __shfl_sync(0xFFFFFFFFu, local_p, 16);
      const int Reff = min(best_int, min(rL, rR));
      if (Reff >= NO_MRG_INT) break;

      if (rL == Reff || rR == Reff) {
        TokT ia;
        bool is_sym = false;
        if constexpr (COMPACT) {
          const std::uint32_t ab = __ldg(&d_rule_ab_compact[Reff]);
          ia = static_cast<TokT>(ab >> 16);
          const TokT ib = static_cast<TokT>(ab & 0xFFFFu);
          is_sym = (ia == ib);
        } else {
          const std::uint64_t ab = __ldg(&d_rule_ab_wide[Reff]);
          ia = static_cast<TokT>(ab >> 32);
          const TokT ib = static_cast<TokT>(ab & 0xFFFFFFFFULL);
          is_sym = (ia == ib);
        }

        int did_pop_l0 = 0;
        if (lane == 0) {
          if (rL == Reff && ws.head >= 0) {
            ws.left_open = 1;
            did_pop_l0   = 1;
            if (!is_sym) {
              const int h   = ws.head;
              const int hsi = warp_pad_idx<IPT_SHIFT>(h);
              const int nh  = static_cast<int>(ws.nx[hsi]);
              ws.nx[hsi] = DEAD16;
              ws.rk[hsi] = NO_MRG;
              ws.head    = nh;
              if (nh >= 0) ws.pv[warp_pad_idx<IPT_SHIFT>(nh)] = NIL16;
              else ws.tail = -1;
            } else {
              int h = ws.head;
              while (h >= 0) {
                const int hsi = warp_pad_idx<IPT_SHIFT>(h);
                if (ws.tk[hsi] != ia) break;
                const bool had_bar = ((ws.flg[hsi] & 2u) != 0u);
                const int nh = static_cast<int>(ws.nx[hsi]);
                ws.nx[hsi] = DEAD16;
                ws.rk[hsi] = NO_MRG;
                h = nh;
                if (had_bar) break;
              }
              ws.head = h;
              if (h >= 0) ws.pv[warp_pad_idx<IPT_SHIFT>(h)] = NIL16;
              else ws.tail = -1;
            }
          }

          if (ws.head >= 0 && rR == Reff && ws.tail >= 0) {
            bool pop_right = false;
            if (!is_sym) {
              pop_right = true;
            } else {
              int k_run = 0;
              int cur   = ws.tail;
              while (cur >= 0) {
                const int csi = warp_pad_idx<IPT_SHIFT>(cur);
                if (cur != ws.tail && ((ws.flg[csi] & 2u) != 0u)) break;
                if (ws.tk[csi] != ia) break;
                ++k_run;
                cur = static_cast<int>(ws.pv[csi]);
              }
              if ((k_run & 1) == 1) pop_right = true;
            }
            if (pop_right) {
              ws.right_open = 1;
              did_pop_l0    = 1;
              const int t   = ws.tail;
              const int tsi = warp_pad_idx<IPT_SHIFT>(t);
              const int pt  = static_cast<int>(ws.pv[tsi]);
              ws.nx[tsi] = DEAD16;
              ws.rk[tsi] = NO_MRG;
              ws.tail    = pt;
              if (pt >= 0) {
                const int ptsi = warp_pad_idx<IPT_SHIFT>(pt);
                ws.nx[ptsi] = NIL16;
                ws.rk[ptsi] = NO_MRG;
              } else {
                ws.head = -1;
              }
            }
          }
        }
        __syncwarp(0xFFFFFFFFu);
        if (ws.head < 0) break;
        const int did_pop = __shfl_sync(0xFFFFFFFFu, did_pop_l0, 0);
        if (did_pop) continue;  // Drain exposed boundary pops before multi-rank wavefront (Co-Scientist 1.4)
        H_lim = best_int + 1;   // Even-length right-tail homopolymer merges cleanly at single rank best_int
      } else {
        H_lim = min(H_cand, min(rL, rR));
        if (H_lim <= best_int) H_lim = best_int + 1;
      }
    } else {
      if (best_int >= NO_MRG_INT) break;
    }

    // 2. O(1) 3-Ballot (x, v, f) Unified Multi-Rank Wavefront Firing (0 arrays, 0 register spills!)
    const RankT H_val = static_cast<RankT>(min(H_lim, NO_MRG_INT));
    std::uint32_t loc_x_bits = 0u;
    std::uint32_t loc_v_bits = 0u;
    std::uint32_t loc_f_bits = 0u;
    std::uint32_t cand_mask  = 0u;
    std::uint8_t  cur_x = 0u;
    std::uint8_t  cur_v = 0u;
    std::uint8_t  cur_f = 0u;

    m_iter = alive_mask;
    while (m_iter != 0u) {
      const int j  = __ffs(m_iter) - 1;
      m_iter &= (m_iter - 1u);
      const int si = warp_pad_idx<IPT_SHIFT>(base_idx + j);
      const RankT rk_k = ws.rk[si];
      if (rk_k >= H_val) {
        cur_x = 0u;
        cur_v = 0u;
        cur_f = 1u;
      } else {
        const int p_prev = static_cast<int>(ws.pv[si]);
        const RankT r_prev = (p_prev >= 0) ? ws.rk[warp_pad_idx<IPT_SHIFT>(p_prev)] : NO_MRG;
        if (rk_k != r_prev) {
          cur_x = 1u;
          cur_v = (rk_k < r_prev) ? 1u : 0u;
          cur_f = 1u;
        } else {
          cur_x ^= 1u;
        }
        const std::uint32_t bit = (1u << j);
        if (cur_x) loc_x_bits |= bit;
        if (cur_v) loc_v_bits |= bit;
        if (cur_f) loc_f_bits |= bit;
        cand_mask |= bit;
      }
    }

    const std::uint32_t mask_x  = __ballot_sync(0xFFFFFFFFu, cur_x != 0u);
    const std::uint32_t mask_v  = __ballot_sync(0xFFFFFFFFu, cur_v != 0u);
    const std::uint32_t mask_f  = __ballot_sync(0xFFFFFFFFu, cur_f != 0u);
    const std::uint32_t lower   = (1u << lane) - 1u;
    const std::uint32_t prev_f  = mask_f & lower;
    const std::uint32_t r_lane  = prev_f ? (31u - __clz(prev_f)) : 0u;
    const std::uint32_t active  = lower & ~((1u << r_lane) - 1u);
    const std::uint32_t carry_x = static_cast<std::uint32_t>(__popc(mask_x & active) & 1);
    const std::uint32_t carry_v = prev_f ? ((mask_v >> r_lane) & 1u) : 0u;

    std::uint32_t fired_local_mask = 0u;
    std::uint32_t c_iter = cand_mask;
    while (c_iter != 0u) {
      const int j = __ffs(c_iter) - 1;
      c_iter &= (c_iter - 1u);
      const std::uint32_t lf    = (loc_f_bits >> j) & 1u;
      const std::uint32_t lx    = (loc_x_bits >> j) & 1u;
      const std::uint32_t lv    = (loc_v_bits >> j) & 1u;
      const std::uint32_t par_k = lf ? lx : (lx ^ carry_x);
      const std::uint32_t ok_k  = lf ? lv : carry_v;
      if (par_k & ok_k) {
        const int si = warp_pad_idx<IPT_SHIFT>(base_idx + j);
        const int q  = static_cast<int>(ws.nx[si]);
        const RankT r_next = (q >= 0) ? ws.rk[warp_pad_idx<IPT_SHIFT>(q)] : NO_MRG;
        if (ws.rk[si] <= r_next) {
          ws.flg[si] |= 1u;
          fired_local_mask |= (1u << j);
        }
      }
    }
    __syncwarp(0xFFFFFFFFu);

    // 3. Commit disjoint DLL splices & propagate right-hand barrier bit (bit 1 of flg)
    std::uint32_t f_iter = fired_local_mask;
    while (f_iter != 0u) {
      const int j   = __ffs(f_iter) - 1;
      f_iter &= (f_iter - 1u);
      const int p   = base_idx + j;
      const int si  = warp_pad_idx<IPT_SHIFT>(p);
      const int q   = static_cast<int>(ws.nx[si]);
      const int qsi = warp_pad_idx<IPT_SHIFT>(q);
      const std::int16_t ool = ws.nx[qsi];
      ws.tk[si]  = ws.nt[si];
      if constexpr (IS_HALO) ws.eb[si] = ws.eb[qsi];
      ws.flg[si] = static_cast<std::uint8_t>(1u | (ws.flg[qsi] & 2u));
      ws.nx[si]  = ool;
      ws.nx[qsi] = DEAD16;
      ws.rk[qsi] = NO_MRG;
      if (ool != NIL16) {
        ws.pv[warp_pad_idx<IPT_SHIFT>(ool)] = static_cast<std::int16_t>(p);
      } else {
        ws.tail = p;
      }
    }
    __syncwarp(0xFFFFFFFFu);

    // 4. Re-hash right neighbor and non-fired left neighbor (deduplicating adjacent fired probes!)
    f_iter = fired_local_mask;
    while (f_iter != 0u) {
      const int j   = __ffs(f_iter) - 1;
      f_iter &= (f_iter - 1u);
      const int p   = base_idx + j;
      const int psi = warp_pad_idx<IPT_SHIFT>(p);
      const int r_nb = static_cast<int>(ws.nx[psi]);
      if (r_nb >= 0 && ((ws.flg[psi] & 2u) == 0u)) {
        RankT rk_v;
        TokT  nt_v;
        do_lookup(ws.tk[psi], ws.tk[warp_pad_idx<IPT_SHIFT>(r_nb)], rk_v, nt_v);
        ws.rk[psi] = rk_v;
        ws.nt[psi] = nt_v;
      } else {
        ws.rk[psi] = NO_MRG;
      }
      const int l_nb = static_cast<int>(ws.pv[psi]);
      if (l_nb >= 0) {
        const int lsi = warp_pad_idx<IPT_SHIFT>(l_nb);
        if ((ws.flg[lsi] & 1u) == 0u) {
          if ((ws.flg[lsi] & 2u) == 0u) {
            RankT rk_v;
            TokT  nt_v;
            do_lookup(ws.tk[lsi], ws.tk[psi], rk_v, nt_v);
            ws.rk[lsi] = rk_v;
            ws.nt[lsi] = nt_v;
          } else {
            ws.rk[lsi] = NO_MRG;
          }
        }
      }
    }
    __syncwarp(0xFFFFFFFFu);

    f_iter = fired_local_mask;
    while (f_iter != 0u) {
      const int j = __ffs(f_iter) - 1;
      f_iter &= (f_iter - 1u);
      ws.flg[warp_pad_idx<IPT_SHIFT>(base_idx + j)] &= ~1u;
    }
    __syncwarp(0xFFFFFFFFu);
  }

  // 5. Bit-packed warp-level prefix-sum output compaction (0 local arrays, 0 __syncthreads!)
  if (ws.head < 0) {
    alive_mask = 0u;
  } else {
    std::uint32_t m_chk = alive_mask;
    while (m_chk != 0u) {
      const int j = __ffs(m_chk) - 1;
      m_chk &= (m_chk - 1u);
      if (ws.nx[warp_pad_idx<IPT_SHIFT>(base_idx + j)] == DEAD16) {
        alive_mask &= ~(1u << j);
      }
    }
  }
  const int lane_cnt = __popc(alive_mask);

  int pref = lane_cnt;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int up = __shfl_up_sync(0xFFFFFFFFu, pref, d);
    if (lane >= d) pref += up;
  }
  const int lane_base = pref - lane_cnt;
  const int total_out = __shfl_sync(0xFFFFFFFFu, pref, 31);

  if constexpr (IS_HALO) {
    const std::size_t row_base = static_cast<std::size_t>(unit_id) * chunk_stride;
    std::uint32_t m_out = alive_mask;
    int k_out = 0;
    while (m_out != 0u) {
      const int j  = __ffs(m_out) - 1;
      m_out &= (m_out - 1u);
      const int i  = base_idx + j;
      const int si = warp_pad_idx<IPT_SHIFT>(i);
      const std::size_t dst = row_base + static_cast<std::size_t>(lane_base + k_out++);
      d_chunk_sb[dst]   = Lm + i;
      d_chunk_eb[dst]   = Lm + static_cast<int>(ws.eb[si]);
      d_chunk_toks[dst] = static_cast<std::int32_t>(ws.tk[si]);
    }
    if (lane == 0) {
      d_chunk_counts[unit_id] = total_out;
    }
  } else {
    std::int32_t* row_out = d_out_tokens + static_cast<std::size_t>(seq_id) * out_stride;
    std::uint32_t m_out = alive_mask;
    int k_out = 0;
    while (m_out != 0u) {
      const int j  = __ffs(m_out) - 1;
      m_out &= (m_out - 1u);
      const int si = warp_pad_idx<IPT_SHIFT>(base_idx + j);
      row_out[lane_base + k_out++] = static_cast<std::int32_t>(ws.tk[si]);
    }
    if (zero_tail) {
      for (int col = total_out + lane; col < out_stride; col += 32) {
        row_out[col] = 0;
      }
    }
    if (lane == 0) {
      d_out_lengths[seq_id] = total_out;
      if (d_batch_max_len != nullptr) {
        atomicMax(d_batch_max_len, total_out);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Single-Block On-Chip SRAM Wavefront BPE Kernel (H_dyn + WavefrontMonoidOp +
// 16x16 Shared-Memory Wave-0 Seed LUT + Bit-7 Barrier Support)
// ---------------------------------------------------------------------------

template <int IPT, int IPT_SHIFT>
__global__ void bpe_sram_v2_kernel(
    const std::uint64_t* __restrict__ d_merge_table,
    std::uint32_t                     table_shift,
    std::uint32_t                     table_mask,
    const std::uint16_t* __restrict__ d_min_use16,
    const std::uint8_t* __restrict__  d_seed_code,
    const std::uint64_t* __restrict__ d_seed_lut64,
    const std::uint8_t* __restrict__  d_bytes,
    const std::int64_t* __restrict__  d_byte_offsets,
    const std::uint16_t* __restrict__ d_byte_to_id16,
    bool                              has_barriers,
    std::int32_t* __restrict__        d_out_tokens,
    std::int32_t* __restrict__        d_out_lengths,
    std::int32_t                      out_stride,
    std::int32_t* __restrict__        d_batch_max_len,
    bool                              zero_tail) {
  constexpr int MAX_T = DNATOK_BLOCK_SIZE * IPT;
  extern __shared__ std::uint8_t smem_raw[];

  std::uint16_t* sh_tk    = reinterpret_cast<std::uint16_t*>(smem_raw);
  std::uint16_t* sh_rk    = sh_tk + MAX_T;
  std::uint16_t* sh_nt    = sh_rk + MAX_T;
  std::int16_t*  sh_nx    = reinterpret_cast<std::int16_t*>(sh_nt + MAX_T);
  std::int16_t*  sh_pv    = sh_nx + MAX_T;
  std::uint8_t*  sh_flags = reinterpret_cast<std::uint8_t*>(sh_pv + MAX_T);  // bit 0: fired, bit 1: br
  std::uint8_t*  sh_dirty = sh_flags + MAX_T;

  using BlockScanU32 = cub::BlockScan<std::uint32_t, DNATOK_BLOCK_SIZE>;
  __shared__ typename BlockScanU32::TempStorage scan_storage;
  __shared__ int sh_warp_min[16];
  __shared__ std::uint8_t  sh_seed_code[256];
  __shared__ std::uint64_t sh_seed_lut[256];

  const int seq_id = blockIdx.x;
  const int tid    = threadIdx.x;
  sh_seed_code[tid] = d_seed_code[tid];
  sh_seed_lut[tid]  = d_seed_lut64[tid];

  const std::int64_t byte_start = d_byte_offsets[seq_id];
  const std::int64_t byte_end   = d_byte_offsets[seq_id + 1];
  const int n = static_cast<int>(byte_end - byte_start);

  std::int32_t* row_out =
      d_out_tokens + static_cast<std::size_t>(seq_id) * out_stride;

  if (n <= 0) {
    if (zero_tail) {
      for (int c = tid; c < out_stride; c += DNATOK_BLOCK_SIZE) row_out[c] = 0;
    }
    if (tid == 0) d_out_lengths[seq_id] = 0;
    return;
  }
  if (n > MAX_T) {
    if (tid == 0) d_out_lengths[seq_id] = -1;
    return;
  }

  const int base_idx = tid << IPT_SHIFT;

  for (int i = tid; i < MAX_T; i += DNATOK_BLOCK_SIZE) {
    if (i < n) {
      const std::uint8_t raw = d_bytes[byte_start + i];
      const std::uint8_t ch  = has_barriers ? (raw & 0x7Fu) : raw;
      const std::uint8_t br  = has_barriers ? ((raw >> 7) & 1u) : 0u;
      sh_tk[i]    = d_byte_to_id16[ch];
      sh_flags[i] = static_cast<std::uint8_t>(br << 1);
      sh_nx[i]    = (i < n - 1) ? static_cast<std::int16_t>(i + 1) : NIL16;
      sh_pv[i]    = (i > 0)     ? static_cast<std::int16_t>(i - 1) : NIL16;
    } else {
      sh_flags[i] = 0u;
      sh_nx[i]    = DEAD16;
      sh_rk[i]    = NO_MERGE16;
    }
  }
  __syncthreads();

  for (int i = tid; i < n; i += DNATOK_BLOCK_SIZE) {
    if (i < n - 1 && ((sh_flags[i] & 2u) == 0u)) {
      const std::uint8_t ch0 = has_barriers ? (d_bytes[byte_start + i] & 0x7Fu)     : d_bytes[byte_start + i];
      const std::uint8_t ch1 = has_barriers ? (d_bytes[byte_start + i + 1] & 0x7Fu) : d_bytes[byte_start + i + 1];
      const std::uint8_t c0  = sh_seed_code[ch0];
      const std::uint8_t c1  = sh_seed_code[ch1];
      if (c0 < 15u && c1 < 15u) {
        const std::uint64_t sv  = sh_seed_lut[(static_cast<int>(c0) << 4) | static_cast<int>(c1)];
        const std::uint32_t srk = static_cast<std::uint32_t>(sv >> 32);
        if (srk == NO_MERGE32) {
          sh_rk[i] = NO_MERGE16;
          sh_nt[i] = 0u;
        } else {
          sh_rk[i] = static_cast<std::uint16_t>(srk);
          sh_nt[i] = static_cast<std::uint16_t>(sv & 0xFFFFu);
        }
      } else {
        std::uint16_t rk, nt;
        lookup_pair_compact(d_merge_table, table_shift, table_mask,
                            sh_tk[i], sh_tk[i + 1], rk, nt);
        sh_rk[i] = rk;
        sh_nt[i] = nt;
      }
    } else {
      sh_rk[i] = NO_MERGE16;
      sh_nt[i] = 0u;
    }
  }
  sh_dirty[tid] = 1u;
  __syncthreads();

  int my_min  = static_cast<int>(NO_MERGE16);
  int my_hdyn = static_cast<int>(NO_MERGE16);

  while (true) {
    if (sh_dirty[tid]) {
      int m  = static_cast<int>(NO_MERGE16);
      int mh = static_cast<int>(NO_MERGE16);
      #pragma unroll
      for (int j = 0; j < IPT; ++j) {
        const int idx = base_idx + j;
        if (idx < n && sh_nx[idx] != DEAD16) {
          const int r = static_cast<int>(sh_rk[idx]);
          if (r < static_cast<int>(NO_MERGE16)) {
            if (r < m) m = r;
            const int mu = static_cast<int>(__ldg(&d_min_use16[sh_nt[idx]]));
            if (mu < mh) mh = mu;
          }
        }
      }
      my_min        = m;
      my_hdyn       = mh;
      sh_dirty[tid] = 0u;
    }

    int R     = static_cast<int>(NO_MERGE16);
    int H_dyn = static_cast<int>(NO_MERGE16);
    block_min2_reduce(my_min, my_hdyn, sh_warp_min, R, H_dyn);
    if (R >= static_cast<int>(NO_MERGE16)) break;

    const int H_lim = (H_dyn <= R) ? (R + 1) : min(H_dyn, static_cast<int>(NO_MERGE16));
    const std::uint16_t H_val = static_cast<std::uint16_t>(H_lim);

    std::uint32_t elems[IPT];
    std::uint32_t prefs[IPT];
    #pragma unroll
    for (int j = 0; j < IPT; ++j) {
      const int p = base_idx + j;
      if (p >= n || sh_nx[p] == DEAD16) {
        elems[j] = 0u;
      } else {
        const std::uint16_t rk_p = sh_rk[p];
        if (rk_p >= H_val) {
          elems[j] = 4u;
        } else {
          const int p_prev = static_cast<int>(sh_pv[p]);
          const std::uint16_t r_prev = (p_prev >= 0) ? sh_rk[p_prev] : NO_MERGE16;
          if (rk_p != r_prev) {
            elems[j] = 4u | ((rk_p < r_prev) ? 2u : 0u) | 1u;
          } else {
            elems[j] = 1u;
          }
        }
      }
    }
    BlockScanU32(scan_storage).InclusiveScan(elems, prefs, WavefrontMonoidOp());
    #pragma unroll
    for (int j = 0; j < IPT; ++j) {
      if (elems[j] != 0u && elems[j] != 4u && ((prefs[j] & 3u) == 3u)) {
        const int p = base_idx + j;
        const int q = static_cast<int>(sh_nx[p]);
        const std::uint16_t r_next = (q >= 0) ? sh_rk[q] : NO_MERGE16;
        if (sh_rk[p] <= r_next) {
          sh_flags[p] |= 1u;
        }
      }
    }
    __syncthreads();

    int q_saved[IPT];
    #pragma unroll
    for (int j = 0; j < IPT; ++j) {
      const int p = base_idx + j;
      if (p < n && (sh_flags[p] & 1u)) {
        const int q = static_cast<int>(sh_nx[p]);
        q_saved[j]  = q;
        const std::int16_t ool = sh_nx[q];
        sh_tk[p]    = sh_nt[p];
        sh_flags[p] = static_cast<std::uint8_t>((sh_flags[p] & 1u) | (sh_flags[q] & 2u));
        sh_nx[p]    = ool;
        sh_nx[q]    = DEAD16;
        sh_rk[q]    = NO_MERGE16;
        if (ool != NIL16) sh_pv[ool] = static_cast<std::int16_t>(p);
        sh_dirty[tid]             = 1u;
        sh_dirty[q >> IPT_SHIFT]  = 1u;
      } else {
        q_saved[j] = -1;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < IPT; ++j) {
      if (q_saved[j] >= 0) {
        const int p    = base_idx + j;
        const int r_nb = static_cast<int>(sh_nx[p]);
        if (r_nb >= 0 && ((sh_flags[p] & 2u) == 0u)) {
          std::uint16_t rk, nt;
          lookup_pair_compact(d_merge_table, table_shift, table_mask,
                              sh_tk[p], sh_tk[r_nb], rk, nt);
          sh_rk[p] = rk;
          sh_nt[p] = nt;
        } else {
          sh_rk[p] = NO_MERGE16;
        }
        const int l_nb = static_cast<int>(sh_pv[p]);
        if (l_nb >= 0 && ((sh_flags[l_nb] & 1u) == 0u)) {
          if ((sh_flags[l_nb] & 2u) == 0u) {
            std::uint16_t rk, nt;
            lookup_pair_compact(d_merge_table, table_shift, table_mask,
                                sh_tk[l_nb], sh_tk[p], rk, nt);
            sh_rk[l_nb] = rk;
            sh_nt[l_nb] = nt;
          } else {
            sh_rk[l_nb] = NO_MERGE16;
          }
          sh_dirty[l_nb >> IPT_SHIFT] = 1u;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < IPT; ++j) {
      if (q_saved[j] >= 0) sh_flags[base_idx + j] &= ~1u;
    }
    __syncthreads();
  }

  std::uint32_t alive[IPT];
  std::uint32_t out_off[IPT];
  #pragma unroll
  for (int j = 0; j < IPT; ++j) {
    const int i = base_idx + j;
    alive[j] = (i < n && sh_nx[i] != DEAD16) ? 1u : 0u;
  }
  std::uint32_t total_out = 0u;
  BlockScanU32(scan_storage).ExclusiveSum(alive, out_off, total_out);

  #pragma unroll
  for (int j = 0; j < IPT; ++j) {
    if (alive[j]) {
      row_out[out_off[j]] = static_cast<std::int32_t>(sh_tk[base_idx + j]);
    }
  }
  if (zero_tail) {
    for (int col = static_cast<int>(total_out) + tid; col < out_stride;
         col += DNATOK_BLOCK_SIZE) {
      row_out[col] = 0;
    }
  }
  if (tid == 0) {
    const int tot_i = static_cast<int>(total_out);
    d_out_lengths[seq_id] = tot_i;
    if (d_batch_max_len != nullptr) {
      atomicMax(d_batch_max_len, tot_i);
    }
  }
}

// ---------------------------------------------------------------------------
// Device-side Substring Exact BPE Solver (shared by Global Fallback & On-Device Phase-2 Gap Fix)
// ---------------------------------------------------------------------------

__device__ int solve_bpe_interval_global_device(
    const MergeSlot128* __restrict__ d_wide_table,
    std::uint32_t                    table_shift,
    std::uint32_t                    table_mask,
    const std::uint32_t* __restrict__ d_sym_bits,
    const std::uint8_t* __restrict__ seq_bytes,
    int                              n,
    const std::int32_t* __restrict__ d_byte_to_id32,
    bool                             has_barriers,
    bool                             force_last_no_barrier,
    std::int32_t* __restrict__       tk,
    std::int32_t* __restrict__       nx,
    std::int32_t* __restrict__       pv,
    std::uint32_t* __restrict__      rk,
    std::int32_t* __restrict__       nt,
    std::uint8_t* __restrict__       fired_br,  // low bit: fired, bit 1: barrier_r
    std::int32_t* __restrict__       dst_out,
    int*                             sh_warp_min,
    std::uint32_t&                   sh_seg_carry,
    std::uint32_t&                   sh_out_carry,
    cub::BlockScan<std::uint32_t, DNATOK_BLOCK_SIZE>::TempStorage& scan_storage) {
  using BlockScanU32 = cub::BlockScan<std::uint32_t, DNATOK_BLOCK_SIZE>;
  const int tid = threadIdx.x;
  if (n <= 0) return 0;

  for (int i = tid; i < n; i += DNATOK_BLOCK_SIZE) {
    const std::uint8_t raw = seq_bytes[i];
    const std::uint8_t ch  = has_barriers ? (raw & 0x7Fu) : raw;
    std::uint8_t brv = (has_barriers && !(force_last_no_barrier && i == n - 1))
                           ? ((raw >> 7) & 1u)
                           : 0u;
    tk[i]       = d_byte_to_id32[ch];
    nx[i]       = (i < n - 1) ? (i + 1) : NIL32;
    pv[i]       = (i > 0)     ? (i - 1) : NIL32;
    fired_br[i] = static_cast<std::uint8_t>(brv << 1);
  }
  __syncthreads();

  for (int i = tid; i < n; i += DNATOK_BLOCK_SIZE) {
    if (i < n - 1 && ((fired_br[i] & 2u) == 0u)) {
      std::uint32_t r;
      std::int32_t  new_t;
      lookup_pair_wide(d_wide_table, table_shift, table_mask,
                       tk[i], tk[i + 1], r, new_t);
      rk[i] = r;
      nt[i] = new_t;
    } else {
      rk[i] = NO_MERGE32;
      nt[i] = 0;
    }
  }
  __syncthreads();

  while (true) {
    int local_min = static_cast<int>(NO_MERGE32);
    for (int i = tid; i < n; i += DNATOK_BLOCK_SIZE) {
      if (nx[i] != DEAD32 && rk[i] != NO_MERGE32) {
        const int r = static_cast<int>(rk[i]);
        if (r < local_min) local_min = r;
      }
    }
    const int R = block_min_reduce(local_min, sh_warp_min);
    if (R >= static_cast<int>(NO_MERGE32)) break;

    const std::uint32_t R32 = static_cast<std::uint32_t>(R);
    const bool is_sym = ((__ldg(&d_sym_bits[R >> 5]) >> (R & 31)) & 1u) != 0u;

    if (!is_sym) {
      for (int p = tid; p < n; p += DNATOK_BLOCK_SIZE) {
        if (nx[p] >= 0 && rk[p] == R32) fired_br[p] |= 1u;
      }
    } else {
      if (tid == 0) sh_seg_carry = 0u;
      __syncthreads();
      SegParityOp op;
      for (int base = 0; base < n; base += DNATOK_BLOCK_SIZE) {
        const int p = base + tid;
        std::uint32_t elem = 0u;
        if (p < n && nx[p] != DEAD32) {
          elem = (nx[p] >= 0 && rk[p] == R32) ? 1u : 2u;
        }
        std::uint32_t pref = 0u;
        std::uint32_t agg  = 0u;
        BlockScanU32(scan_storage).ExclusiveScan(elem, pref, 0u, op, agg);
        const std::uint32_t full_pref = op(sh_seg_carry, pref);
        if (elem == 1u && ((full_pref & 1u) == 0u)) {
          fired_br[p] |= 1u;
        }
        __syncthreads();
        if (tid == 0) sh_seg_carry = op(sh_seg_carry, agg);
        __syncthreads();
      }
    }
    __syncthreads();

    for (int p = tid; p < n; p += DNATOK_BLOCK_SIZE) {
      if (fired_br[p] & 1u) {
        const int q   = nx[p];
        const int ool = nx[q];
        tk[p]       = nt[p];
        fired_br[p] = static_cast<std::uint8_t>((fired_br[p] & 1u) | (fired_br[q] & 2u));
        nx[p]       = ool;
        nx[q]       = DEAD32;
        rk[q]       = NO_MERGE32;
        if (ool != NIL32) pv[ool] = p;
      }
    }
    __syncthreads();

    for (int p = tid; p < n; p += DNATOK_BLOCK_SIZE) {
      if (fired_br[p] & 1u) {
        const int r_nb = nx[p];
        if (r_nb >= 0 && ((fired_br[p] & 2u) == 0u)) {
          std::uint32_t r;
          std::int32_t  new_t;
          lookup_pair_wide(d_wide_table, table_shift, table_mask,
                           tk[p], tk[r_nb], r, new_t);
          rk[p] = r;
          nt[p] = new_t;
        } else {
          rk[p] = NO_MERGE32;
        }
        const int l_nb = pv[p];
        if (l_nb >= 0 && ((fired_br[l_nb] & 1u) == 0u)) {
          if ((fired_br[l_nb] & 2u) == 0u) {
            std::uint32_t r;
            std::int32_t  new_t;
            lookup_pair_wide(d_wide_table, table_shift, table_mask,
                             tk[l_nb], tk[p], r, new_t);
            rk[l_nb] = r;
            nt[l_nb] = new_t;
          } else {
            rk[l_nb] = NO_MERGE32;
          }
        }
      }
    }
    __syncthreads();

    for (int p = tid; p < n; p += DNATOK_BLOCK_SIZE) {
      if (fired_br[p] & 1u) fired_br[p] &= ~1u;
    }
    __syncthreads();
  }

  if (tid == 0) sh_out_carry = 0u;
  __syncthreads();
  for (int base = 0; base < n; base += DNATOK_BLOCK_SIZE) {
    const int i = base + tid;
    const std::uint32_t alive = (i < n && nx[i] != DEAD32) ? 1u : 0u;
    std::uint32_t off_local   = 0u;
    std::uint32_t tile_agg    = 0u;
    BlockScanU32(scan_storage).ExclusiveSum(alive, off_local, tile_agg);
    if (alive) {
      dst_out[sh_out_carry + off_local] = tk[i];
    }
    __syncthreads();
    if (tid == 0) sh_out_carry += tile_agg;
    __syncthreads();
  }
  return static_cast<int>(sh_out_carry);
}

// Fast GPU seam check + zero-gap stitch kernel (1 CTA of 256 threads per sequence)
__global__ void bpe_halo_stitch_fast_kernel(
    const std::int64_t* __restrict__ d_byte_offsets,
    const std::int32_t* __restrict__ d_seq_chunk_start,
    const std::int32_t* __restrict__ d_seq_chunk_count,
    const std::int32_t* __restrict__ d_chunk_sb,
    const std::int32_t* __restrict__ d_chunk_eb,
    const std::int32_t* __restrict__ d_chunk_toks,
    const std::int32_t* __restrict__ d_chunk_counts,
    std::int32_t                     chunk_stride,
    std::int32_t* __restrict__       d_out_tokens,
    std::int32_t* __restrict__       d_out_lengths,
    std::int32_t                     out_stride,
    std::int32_t* __restrict__       d_gap_seq_count,
    std::int32_t* __restrict__       d_batch_max_len,
    bool                             zero_tail) {
  const int seq_id = blockIdx.x;
  const int tid    = threadIdx.x;
  const int L = static_cast<int>(d_byte_offsets[seq_id + 1] - d_byte_offsets[seq_id]);
  std::int32_t* row_out =
      d_out_tokens + static_cast<std::size_t>(seq_id) * out_stride;

  if (L <= 0) {
    if (zero_tail) {
      for (int c = tid; c < out_stride; c += blockDim.x) row_out[c] = 0;
    }
    if (tid == 0) d_out_lengths[seq_id] = 0;
    return;
  }

  constexpr int MAX_SH_SEGS = 256;
  __shared__ int sh_failed;
  __shared__ int sh_total_len;
  __shared__ int sh_n_segs;
  __shared__ int sh_seg_cid[MAX_SH_SEGS];
  __shared__ int sh_seg_lo[MAX_SH_SEGS];
  __shared__ int sh_seg_take[MAX_SH_SEGS];
  __shared__ int sh_seg_off[MAX_SH_SEGS];

  if (tid == 0) {
    const int c_start = d_seq_chunk_start[seq_id];
    const int c_num   = d_seq_chunk_count[seq_id];
    int cur_pos = 0;
    int out_idx = 0;
    int n_segs  = 0;
    bool gap    = false;

    for (int m = 0; m < c_num; ++m) {
      const int cid = c_start + m;
      const int cnt = d_chunk_counts[cid];
      if (cnt <= 0) continue;
      const std::size_t base = static_cast<std::size_t>(cid) * chunk_stride;
      if (d_chunk_sb[base] > cur_pos) {
        gap = true;
        break;
      }
      int lo = 0, hi = cnt;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (d_chunk_sb[base + mid] < cur_pos) lo = mid + 1;
        else hi = mid;
      }
      if (lo < cnt) {
        if (d_chunk_sb[base + lo] != cur_pos) {
          gap = true;
          break;
        }
        const int take = cnt - lo;
        if (n_segs < MAX_SH_SEGS) {
          sh_seg_cid[n_segs]  = cid;
          sh_seg_lo[n_segs]   = lo;
          sh_seg_take[n_segs] = take;
          sh_seg_off[n_segs]  = out_idx;
          ++n_segs;
        } else {
          for (int k = lo; k < cnt; ++k) {
            row_out[out_idx + (k - lo)] = d_chunk_toks[base + k];
          }
        }
        out_idx += take;
        cur_pos = d_chunk_eb[base + cnt - 1];
      }
    }
    if (cur_pos != L) gap = true;

    if (gap) {
      sh_failed = 1;
      sh_n_segs = 0;
      d_out_lengths[seq_id] = -3;
      atomicAdd(d_gap_seq_count, 1);
    } else {
      sh_failed    = 0;
      sh_n_segs    = n_segs;
      sh_total_len = out_idx;
      d_out_lengths[seq_id] = out_idx;
      if (d_batch_max_len != nullptr) {
        atomicMax(d_batch_max_len, out_idx);
      }
    }
  }
  __syncthreads();

  if (!sh_failed) {
    for (int s = 0; s < sh_n_segs; ++s) {
      const std::size_t base = static_cast<std::size_t>(sh_seg_cid[s]) * chunk_stride;
      const int lo   = sh_seg_lo[s];
      const int take = sh_seg_take[s];
      const int off  = sh_seg_off[s];
      for (int j = tid; j < take; j += blockDim.x) {
        row_out[off + j] = d_chunk_toks[base + lo + j];
      }
    }
    if (zero_tail) {
      for (int col = sh_total_len + tid; col < out_stride; col += blockDim.x) {
        row_out[col] = 0;
      }
    }
  }
}

// Unconditional Zero-Host-Sync On-Device Phase-2 Gap Re-Solver!
// Exits on line 1 in ~1.5 us when *d_gap_seq_count == 0 (99.99%+ of batches).
// When an extreme >2H homopolymer/cascade leaves an uncovered seam interval,
// automatically merges adjacent uncovered intervals and solves each isolated
// gap exactly on GPU in the global DLL workspace without CPU round-trips!
__global__ void bpe_phase2_reconcile_device_kernel(
    const std::int32_t* __restrict__ d_gap_seq_count,
    const MergeSlot128* __restrict__ d_wide_table,
    std::uint32_t                    table_shift,
    std::uint32_t                    table_mask,
    const std::uint32_t* __restrict__ d_sym_bits,
    const std::uint8_t* __restrict__ d_bytes,
    const std::int64_t* __restrict__ d_byte_offsets,
    const std::int32_t* __restrict__ d_byte_to_id32,
    bool                             has_barriers,
    const std::int32_t* __restrict__ d_seq_chunk_start,
    const std::int32_t* __restrict__ d_seq_chunk_count,
    const std::int32_t* __restrict__ d_chunk_sb,
    const std::int32_t* __restrict__ d_chunk_eb,
    const std::int32_t* __restrict__ d_chunk_toks,
    const std::int32_t* __restrict__ d_chunk_counts,
    std::int32_t                     chunk_stride,
    std::int32_t* __restrict__       d_tk_ws,
    std::int32_t* __restrict__       d_nx_ws,
    std::int32_t* __restrict__       d_pv_ws,
    std::uint32_t* __restrict__      d_rk_ws,
    std::int32_t* __restrict__       d_nt_ws,
    std::uint8_t* __restrict__       d_fired_ws,
    std::int32_t                     ws_stride,
    std::int32_t* __restrict__       d_out_tokens,
    std::int32_t* __restrict__       d_out_lengths,
    std::int32_t                     out_stride,
    std::int32_t* __restrict__       d_batch_max_len,
    bool                             zero_tail) {
  if (*d_gap_seq_count == 0) return;
  const int seq_id = blockIdx.x;
  if (d_out_lengths[seq_id] != -3) return;

  using BlockScanU32 = cub::BlockScan<std::uint32_t, DNATOK_BLOCK_SIZE>;
  __shared__ typename BlockScanU32::TempStorage scan_storage;
  __shared__ int sh_warp_min[DNATOK_BLOCK_SIZE >> 5];
  __shared__ std::uint32_t sh_seg_carry;
  __shared__ std::uint32_t sh_out_carry;
  __shared__ int sh_cur_pos;
  __shared__ int sh_out_pos;
  __shared__ int sh_lo;

  const int tid = threadIdx.x;
  const std::int64_t seq_start = d_byte_offsets[seq_id];
  const int L = static_cast<int>(d_byte_offsets[seq_id + 1] - seq_start);
  const std::uint8_t* seq_bytes = d_bytes + seq_start;
  std::int32_t* row_out = d_out_tokens + static_cast<std::size_t>(seq_id) * out_stride;

  const std::size_t off = static_cast<std::size_t>(seq_id) * ws_stride;
  std::int32_t*  tk    = d_tk_ws + off;
  std::int32_t*  nx    = d_nx_ws + off;
  std::int32_t*  pv    = d_pv_ws + off;
  std::uint32_t* rk    = d_rk_ws + off;
  std::int32_t*  nt    = d_nt_ws + off;
  std::uint8_t*  fired = d_fired_ws + off;

  if (tid == 0) {
    sh_cur_pos = 0;
    sh_out_pos = 0;
  }
  __syncthreads();

  const int c0    = d_seq_chunk_start[seq_id];
  const int c_num = d_seq_chunk_count[seq_id];

  for (int m = 0; m < c_num; ++m) {
    const int cid = c0 + m;
    const int cnt = d_chunk_counts[cid];
    if (cnt <= 0) continue;
    const std::size_t base = static_cast<std::size_t>(cid) * chunk_stride;

    // 1. If chunk starts past sh_cur_pos, solve gap [sh_cur_pos, sb[0])
    int sb0 = d_chunk_sb[base];
    if (sb0 > sh_cur_pos) {
      const int g_len = sb0 - sh_cur_pos;
      const int emitted = solve_bpe_interval_global_device(
          d_wide_table, table_shift, table_mask, d_sym_bits,
          seq_bytes + sh_cur_pos, g_len, d_byte_to_id32,
          has_barriers, /*force_last_no_barrier=*/true,
          tk, nx, pv, rk, nt, fired, row_out + sh_out_pos,
          sh_warp_min, sh_seg_carry, sh_out_carry, scan_storage);
      if (tid == 0) {
        sh_out_pos += emitted;
        sh_cur_pos = sb0;
      }
      __syncthreads();
    }

    // 2. Binary search first token in chunk cid with sb >= sh_cur_pos
    if (tid == 0) {
      int lo = 0, hi = cnt;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (d_chunk_sb[base + mid] < sh_cur_pos) lo = mid + 1;
        else hi = mid;
      }
      sh_lo = lo;
    }
    __syncthreads();

    const int lo = sh_lo;
    if (lo < cnt) {
      const int sb_lo = d_chunk_sb[base + lo];
      if (sb_lo > sh_cur_pos) {
        const int g_len = sb_lo - sh_cur_pos;
        const int emitted = solve_bpe_interval_global_device(
            d_wide_table, table_shift, table_mask, d_sym_bits,
            seq_bytes + sh_cur_pos, g_len, d_byte_to_id32,
            has_barriers, /*force_last_no_barrier=*/true,
            tk, nx, pv, rk, nt, fired, row_out + sh_out_pos,
            sh_warp_min, sh_seg_carry, sh_out_carry, scan_storage);
        if (tid == 0) {
          sh_out_pos += emitted;
          sh_cur_pos = sb_lo;
        }
        __syncthreads();
      }
      const int take = cnt - lo;
      for (int j = tid; j < take; j += DNATOK_BLOCK_SIZE) {
        row_out[sh_out_pos + j] = d_chunk_toks[base + lo + j];
      }
      __syncthreads();
      if (tid == 0) {
        sh_out_pos += take;
        sh_cur_pos = d_chunk_eb[base + cnt - 1];
      }
      __syncthreads();
    }
  }

  if (sh_cur_pos < L) {
    const int g_len = L - sh_cur_pos;
    const int emitted = solve_bpe_interval_global_device(
        d_wide_table, table_shift, table_mask, d_sym_bits,
        seq_bytes + sh_cur_pos, g_len, d_byte_to_id32,
        has_barriers, /*force_last_no_barrier=*/true,
        tk, nx, pv, rk, nt, fired, row_out + sh_out_pos,
        sh_warp_min, sh_seg_carry, sh_out_carry, scan_storage);
    if (tid == 0) {
      sh_out_pos += emitted;
      sh_cur_pos = L;
    }
    __syncthreads();
  }

  const int final_len = sh_out_pos;
  if (zero_tail) {
    for (int col = final_len + tid; col < out_stride; col += DNATOK_BLOCK_SIZE) {
      row_out[col] = 0;
    }
  }
  if (tid == 0) {
    d_out_lengths[seq_id] = final_len;
    if (d_batch_max_len != nullptr) {
      atomicMax(d_batch_max_len, final_len);
    }
  }
}

__global__ void bpe_global_v2_kernel(
    const MergeSlot128* __restrict__ d_wide_table,
    std::uint32_t                    table_shift,
    std::uint32_t                    table_mask,
    const std::uint32_t* __restrict__ d_sym_bits,
    const std::uint8_t* __restrict__  d_bytes,
    const std::int64_t* __restrict__  d_byte_offsets,
    const std::int32_t* __restrict__  d_byte_to_id32,
    bool                              has_barriers,
    std::int32_t* __restrict__        d_tk_ws,
    std::int32_t* __restrict__        d_nx_ws,
    std::int32_t* __restrict__        d_pv_ws,
    std::uint32_t* __restrict__       d_rk_ws,
    std::int32_t* __restrict__        d_nt_ws,
    std::uint8_t* __restrict__        d_fired_ws,
    std::int32_t* __restrict__        d_out_tokens,
    std::int32_t* __restrict__        d_out_lengths,
    std::int32_t                      ws_stride,
    std::int32_t                      out_stride,
    std::int32_t* __restrict__        d_batch_max_len,
    bool                              zero_tail) {
  using BlockScanU32 = cub::BlockScan<std::uint32_t, DNATOK_BLOCK_SIZE>;
  __shared__ typename BlockScanU32::TempStorage scan_storage;
  __shared__ int sh_warp_min[DNATOK_BLOCK_SIZE >> 5];
  __shared__ std::uint32_t sh_seg_carry;
  __shared__ std::uint32_t sh_out_carry;

  const int seq_id = blockIdx.x;
  const int tid    = threadIdx.x;
  const std::int64_t byte_start = d_byte_offsets[seq_id];
  const int n = static_cast<int>(d_byte_offsets[seq_id + 1] - byte_start);
  std::int32_t* row_out =
      d_out_tokens + static_cast<std::size_t>(seq_id) * out_stride;

  if (n <= 0) {
    if (zero_tail) {
      for (int c = tid; c < out_stride; c += DNATOK_BLOCK_SIZE) row_out[c] = 0;
    }
    if (tid == 0) d_out_lengths[seq_id] = 0;
    return;
  }
  if (n > ws_stride) {
    if (tid == 0) d_out_lengths[seq_id] = -1;
    return;
  }

  const std::size_t off = static_cast<std::size_t>(seq_id) * ws_stride;
  const int total_out = solve_bpe_interval_global_device(
      d_wide_table, table_shift, table_mask, d_sym_bits,
      d_bytes + byte_start, n, d_byte_to_id32,
      has_barriers, /*force_last_no_barrier=*/false,
      d_tk_ws + off, d_nx_ws + off, d_pv_ws + off,
      d_rk_ws + off, d_nt_ws + off, d_fired_ws + off,
      row_out, sh_warp_min, sh_seg_carry, sh_out_carry, scan_storage);

  if (zero_tail) {
    for (int col = total_out + tid; col < out_stride; col += DNATOK_BLOCK_SIZE) {
      row_out[col] = 0;
    }
  }
  if (tid == 0) {
    d_out_lengths[seq_id] = total_out;
    if (d_batch_max_len != nullptr) {
      atomicMax(d_batch_max_len, total_out);
    }
  }
}

// Single-kernel Fused Vocabulary Remap + Right/Left Padding + int64 Attention Mask!
// Replaces 7 separate PyTorch kernels in GPUTokBPEBackend.encode_batch.
__global__ void bpe_remap_pad_mask_kernel(
    const std::int32_t* __restrict__ d_raw_tokens,
    std::int32_t                     raw_stride,
    const std::int32_t* __restrict__ d_lengths,
    const std::int64_t* __restrict__ d_remap,
    std::int64_t                     pad_id,
    bool                             left_pad,
    int                              B,
    int                              out_cols,
    std::int64_t* __restrict__       d_out_ids,
    std::int64_t* __restrict__       d_out_mask) {
  const int b   = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B || col >= out_cols) return;

  const int len = d_lengths[b];
  const std::size_t dst_idx = static_cast<std::size_t>(b) * out_cols + col;
  const std::int32_t* src_row = d_raw_tokens + static_cast<std::size_t>(b) * raw_stride;

  if (!left_pad) {
    if (col < len) {
      d_out_ids[dst_idx]  = __ldg(&d_remap[src_row[col]]);
      d_out_mask[dst_idx] = 1LL;
    } else {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
    }
  } else {
    const int pad_n = out_cols - len;
    if (col >= pad_n && len > 0) {
      d_out_ids[dst_idx]  = __ldg(&d_remap[src_row[col - pad_n]]);
      d_out_mask[dst_idx] = 1LL;
    } else {
      d_out_ids[dst_idx]  = pad_id;
      d_out_mask[dst_idx] = 0LL;
    }
  }
}

// ---------------------------------------------------------------------------
// Host-side Vocab & Table Builder
// ---------------------------------------------------------------------------

struct RuleEntry {
  std::int32_t  id_a;
  std::int32_t  id_b;
  std::int32_t  new_id;
  std::uint32_t rank;
};

struct VocabBuild {
  std::unordered_map<std::string, std::int32_t> token_to_id;
  std::vector<std::string>                      id_to_token;
  std::vector<RuleEntry>                        rules;
  int                                           max_operand_len = 1;

  std::int32_t add_token(const std::string& s) {
    auto it = token_to_id.find(s);
    if (it != token_to_id.end()) return it->second;
    std::int32_t id = static_cast<std::int32_t>(id_to_token.size());
    id_to_token.push_back(s);
    token_to_id.emplace(s, id);
    return id;
  }
};

VocabBuild build_vocab_from_merges(const std::string& merges_path) {
  VocabBuild v;
  for (int b = 0; b < 256; ++b) {
    std::string s;
    if (b < 0x80) {
      s.push_back(static_cast<char>(b));
    } else {
      s.push_back(static_cast<char>(0xC0 | (b >> 6)));
      s.push_back(static_cast<char>(0x80 | (b & 0x3F)));
    }
    v.add_token(s);
  }

  std::ifstream in(merges_path);
  if (!in) throw std::runtime_error("Failed to open merges file: " + merges_path);

  std::unordered_map<std::uint64_t, std::uint32_t> seen_pairs;
  std::string line;
  std::uint32_t rank = 0;
  bool first_line = true;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (first_line) {
      first_line = false;
      if (line.rfind("#version", 0) == 0) continue;
    }
    if (line.empty() || line[0] == '#') continue;
    const std::size_t sp = line.find(' ');
    if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) continue;
    const std::string a = line.substr(0, sp);
    const std::string b = line.substr(sp + 1);
    const std::int32_t id_a   = v.add_token(a);
    const std::int32_t id_b   = v.add_token(b);
    const std::string  merged = a + b;
    const std::int32_t new_id = v.add_token(merged);

    v.max_operand_len = std::max<int>(v.max_operand_len,
                                      static_cast<int>(std::max(a.size(), b.size())));
    const std::uint64_t pk =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(id_a)) << 32) |
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(id_b));
    if (seen_pairs.emplace(pk, rank).second) {
      v.rules.push_back(RuleEntry{id_a, id_b, new_id, rank});
    }
    ++rank;
  }
  return v;
}

// ---------------------------------------------------------------------------
// Mapped / Pinned Host Ring Buffer Slot
// ---------------------------------------------------------------------------

struct HostArenaSlot {
  std::uint8_t* h_bytes    = nullptr;
  std::uint8_t* d_bytes    = nullptr;
  std::size_t   bytes_cap  = 0;

  std::int64_t* h_offs     = nullptr;
  std::int64_t* d_offs     = nullptr;
  std::size_t   offs_cap   = 0;

  std::int32_t* h_scalars  = nullptr;  // [0]=gap_seq_count, [1]=batch_max_len
  std::int32_t* d_scalars  = nullptr;

  cudaEvent_t   done_ev    = nullptr;
  bool          ev_valid   = false;

  void init_event() {
    if (!ev_valid) {
      DNATOK_CHECK_CUDA(cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming));
      ev_valid = true;
    }
    if (!h_scalars) {
      DNATOK_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_scalars),
                                      16 * sizeof(std::int32_t),
                                      cudaHostAllocMapped));
      DNATOK_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_scalars),
                                                 h_scalars, 0));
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
    DNATOK_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_bytes), cap,
                                    cudaHostAllocMapped));
    DNATOK_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_bytes),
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
    DNATOK_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_offs),
                                    cap * sizeof(std::int64_t),
                                    cudaHostAllocMapped));
    DNATOK_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_offs),
                                               h_offs, 0));
    offs_cap = cap;
  }

  void destroy() noexcept {
    if (ev_valid && done_ev) {
      cudaEventDestroy(done_ev);
      done_ev  = nullptr;
      ev_valid = false;
    }
    if (h_bytes) {
      cudaFreeHost(h_bytes);
      h_bytes   = nullptr;
      d_bytes   = nullptr;
      bytes_cap = 0;
    }
    if (h_offs) {
      cudaFreeHost(h_offs);
      h_offs   = nullptr;
      d_offs   = nullptr;
      offs_cap = 0;
    }
    if (h_scalars) {
      cudaFreeHost(h_scalars);
      h_scalars = nullptr;
      d_scalars = nullptr;
    }
  }
};

// Apply ordered C++ normalizers + Bit-7 barrier pre-tokenization to one ASCII slice!
static void transform_and_pack_barriers(
    const char* src,
    std::size_t len,
    const std::vector<NormOp>& norm_ops,
    int pretok_mode,
    std::uint8_t pretok_delim,
    std::string& scratch_a,
    std::string& scratch_b,
    std::vector<std::uint8_t>& out_buf) {
  const char* cur_ptr = src;
  std::size_t cur_len = len;

  if (!norm_ops.empty()) {
    scratch_a.assign(src, len);
    for (const auto& op : norm_ops) {
      if (op.type == NORM_STRIP) {
        std::size_t s = 0, e = scratch_a.size();
        if (op.strip_l) {
          while (s < e && is_ascii_ws(static_cast<std::uint8_t>(scratch_a[s]))) ++s;
        }
        if (op.strip_r) {
          while (e > s && is_ascii_ws(static_cast<std::uint8_t>(scratch_a[e - 1]))) --e;
        }
        if (s > 0 || e < scratch_a.size()) {
          scratch_a = scratch_a.substr(s, e - s);
        }
      } else if (op.type == NORM_LOWERCASE) {
        for (char& c : scratch_a) {
          if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        }
      } else if (op.type == NORM_UPPERCASE) {
        for (char& c : scratch_a) {
          if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
        }
      } else if (op.type == NORM_PREPEND) {
        // Rust tokenizers::normalizers::Prepend is a no-op on empty string ""
        if (!scratch_a.empty() && !op.content.empty()) {
          scratch_b.clear();
          scratch_b.reserve(op.content.size() + scratch_a.size());
          scratch_b.append(op.content);
          scratch_b.append(scratch_a);
          scratch_a.swap(scratch_b);
        }
      } else if (op.type == NORM_REGEX_CARET) {
        // Rust Oniguruma Replace(Regex("^"), content): no-op on "", otherwise
        // inserts content at index 0 and after every non-trailing '\n' (i + 1 < sz).
        if (!scratch_a.empty() && !op.content.empty()) {
          scratch_b.clear();
          scratch_b.reserve(scratch_a.size() + op.content.size() * 2);
          scratch_b.append(op.content);
          const std::size_t sz = scratch_a.size();
          for (std::size_t i = 0; i < sz; ++i) {
            const char ch = scratch_a[i];
            scratch_b.push_back(ch);
            if (ch == '\n' && (i + 1) < sz) {
              scratch_b.append(op.content);
            }
          }
          scratch_a.swap(scratch_b);
        }
      } else if (op.type == NORM_REPLACE_STR) {
        if (!op.pat.empty()) {
          scratch_b.clear();
          scratch_b.reserve(scratch_a.size());
          std::size_t pos = 0;
          while (true) {
            const std::size_t f = scratch_a.find(op.pat, pos);
            if (f == std::string::npos) {
              scratch_b.append(scratch_a, pos, scratch_a.size() - pos);
              break;
            }
            scratch_b.append(scratch_a, pos, f - pos);
            scratch_b.append(op.content);
            pos = f + op.pat.size();
          }
          scratch_a.swap(scratch_b);
        }
      } else if (op.type == NORM_REPLACE_N_RUN) {
        // Exact C++ linear scan for N{min_n,} -> content (e.g. GENA-LM N{10,} -> '-')
        scratch_b.clear();
        scratch_b.reserve(scratch_a.size());
        std::size_t i = 0;
        const std::size_t n_sz = scratch_a.size();
        const std::size_t min_n = static_cast<std::size_t>(std::max(1, op.min_n));
        while (i < n_sz) {
          if (scratch_a[i] == 'N') {
            std::size_t j = i + 1;
            while (j < n_sz && scratch_a[j] == 'N') ++j;
            if (j - i >= min_n) {
              scratch_b.append(op.content);
            } else {
              scratch_b.append(scratch_a, i, j - i);
            }
            i = j;
          } else {
            scratch_b.push_back(scratch_a[i]);
            ++i;
          }
        }
        scratch_a.swap(scratch_b);
      }
    }
    cur_ptr = scratch_a.data();
    cur_len = scratch_a.size();
  }

  out_buf.clear();
  out_buf.reserve(cur_len);

  if (pretok_mode == PRETOK_NONE) {
    const auto* u = reinterpret_cast<const std::uint8_t*>(cur_ptr);
    out_buf.assign(u, u + cur_len);
    return;
  }

  // Enforce all 5 Co-Scientist Piecewise Stuttering Confluence invariants (CE 1A-1E)!
  bool saw_dropped_gap = false;
  for (std::size_t i = 0; i < cur_len; ++i) {
    const std::uint8_t b = static_cast<std::uint8_t>(cur_ptr[i]) & 0x7Fu;
    if (pretok_mode == PRETOK_WHITESPACE) {
      if (is_ascii_ws(b)) {
        saw_dropped_gap = true;
        continue;
      }
      if (!out_buf.empty()) {
        const std::uint8_t prev_b = out_buf.back() & 0x7Fu;
        if (saw_dropped_gap || (is_ascii_word(b) != is_ascii_word(prev_b))) {
          out_buf.back() |= 0x80u;  // CE 1C + word/punct boundary
        }
      }
      out_buf.push_back(b);
      saw_dropped_gap = false;
    } else if (pretok_mode == PRETOK_WHITESPACE_SPL) {
      if (is_ascii_ws(b)) {
        saw_dropped_gap = true;
        continue;
      }
      if (!out_buf.empty() && saw_dropped_gap) {
        out_buf.back() |= 0x80u;  // CE 1C
      }
      out_buf.push_back(b);
      saw_dropped_gap = false;
    } else if (pretok_mode == PRETOK_SPLIT_REMOVED) {
      if (b == pretok_delim) {
        saw_dropped_gap = true;
        continue;
      }
      if (!out_buf.empty() && saw_dropped_gap) {
        out_buf.back() |= 0x80u;  // CE 1C
      }
      out_buf.push_back(b);
      saw_dropped_gap = false;
    } else if (pretok_mode == PRETOK_SPLIT_ISOLATED) {
      // CE 1D: BOTH sides of every isolated delimiter carry a barrier ("A--T" -> ["A","-","-","T"])!
      if (!out_buf.empty()) {
        const std::uint8_t prev_b = out_buf.back() & 0x7Fu;
        if (b == pretok_delim || prev_b == pretok_delim) {
          out_buf.back() |= 0x80u;
        }
      }
      out_buf.push_back(b);
    }
  }
  if (!out_buf.empty()) {
    out_buf.back() &= 0x7Fu;  // clear trailing barrier on final byte
  }
}

// ---------------------------------------------------------------------------
// Public Class: DNATokBPE
// ---------------------------------------------------------------------------

class DNATokBPE {
public:
  DNATokBPE(const std::string& merges_path,
            std::vector<std::int32_t> byte_to_id_lut,
            std::int32_t              max_iters)
      : max_iters_{max_iters > 0 ? max_iters : 1024} {
    if (byte_to_id_lut.size() != 256) {
      throw std::invalid_argument("byte_to_id_lut must have length 256");
    }

    DNATOK_CHECK_CUDA(cudaGetDevice(&device_id_));
    cudaDeviceProp prop{};
    DNATOK_CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id_));
    is_integrated_  = (prop.integrated != 0 && prop.canMapHostMemory != 0);
    num_sms_        = std::max(1, prop.multiProcessorCount);
    max_optin_smem_ = static_cast<int>(prop.sharedMemPerBlockOptin);

    constexpr int smem_4096 = 11 * 4096 + 256;
    cudaFuncAttributes fn_attr4{};
    if (cudaFuncGetAttributes(&fn_attr4, bpe_sram_v2_kernel<16, 4>) == cudaSuccess) {
      const int avail_dyn4 = max_optin_smem_ - static_cast<int>(fn_attr4.sharedSizeBytes);
      if (avail_dyn4 >= smem_4096) {
        if (cudaFuncSetAttribute(
                bpe_sram_v2_kernel<16, 4>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                smem_4096) != cudaSuccess) {
          cudaGetLastError();
        }
      }
    } else {
      cudaGetLastError();
    }

    constexpr int smem_8192 = 11 * 8192 + 256;
    cudaFuncAttributes fn_attr{};
    if (cudaFuncGetAttributes(&fn_attr, bpe_sram_v2_kernel<32, 5>) == cudaSuccess) {
      const int avail_dyn = max_optin_smem_ - static_cast<int>(fn_attr.sharedSizeBytes);
      if (avail_dyn >= smem_8192) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            bpe_sram_v2_kernel<32, 5>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_8192);
        if (attr_err == cudaSuccess) {
          supports_sram_8192_ = true;
        } else {
          cudaGetLastError();
        }
      }
    } else {
      cudaGetLastError();
    }

    vocab_ = build_vocab_from_merges(merges_path);

    const std::int32_t safe_unmapped_id = vocab_.add_token("<__dnatok_unmapped__>");
    std::vector<std::int32_t>  lut32(256);
    std::vector<std::uint16_t> lut16(256);

    const std::size_t V = vocab_.id_to_token.size();
    const std::uint32_t max_rank =
        vocab_.rules.empty() ? 0u : vocab_.rules.back().rank;
    use_compact_ = (V <= 65534 && max_rank < 65534);
    num_merges_  = static_cast<int>(max_rank + 1);

    for (int b = 0; b < 256; ++b) {
      std::int32_t id = byte_to_id_lut[b];
      if (id < 0 || id >= static_cast<std::int32_t>(V)) id = safe_unmapped_id;
      lut32[b] = id;
      lut16[b] = use_compact_ ? static_cast<std::uint16_t>(id) : 0u;
    }

    DNATOK_CHECK_CUDA(cudaMalloc(&d_byte_to_id32_, 256 * sizeof(std::int32_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_byte_to_id32_, lut32.data(),
                                 256 * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice));

    DNATOK_CHECK_CUDA(cudaMalloc(&d_byte_to_id16_, 256 * sizeof(std::uint16_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_byte_to_id16_, lut16.data(),
                                 256 * sizeof(std::uint16_t),
                                 cudaMemcpyHostToDevice));

    const int sym_words = (num_merges_ + 31) >> 5;
    std::vector<std::uint32_t> h_sym_bits(std::max(1, sym_words), 0u);
    std::vector<std::uint32_t> h_rule_ab16(std::max(1, num_merges_), 0u);
    std::vector<std::uint64_t> h_rule_ab32(std::max(1, num_merges_), 0ULL);
    std::vector<std::uint16_t> h_min_right16(V, NO_MERGE16);
    std::vector<std::uint16_t> h_min_left16(V, NO_MERGE16);
    std::vector<std::uint16_t> h_min_use16(V, NO_MERGE16);
    std::vector<std::uint32_t> h_min_right32(V, NO_MERGE32);
    std::vector<std::uint32_t> h_min_left32(V, NO_MERGE32);
    std::vector<std::uint32_t> h_min_use32(V, NO_MERGE32);

    for (const auto& r : vocab_.rules) {
      if (r.id_a == r.id_b) {
        h_sym_bits[r.rank >> 5] |= (1u << (r.rank & 31));
      }
      h_rule_ab32[r.rank] =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.id_a)) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.id_b));
      if (r.rank < h_min_right32[r.id_b]) h_min_right32[r.id_b] = r.rank;
      if (r.rank < h_min_left32[r.id_a])  h_min_left32[r.id_a]  = r.rank;
      if (use_compact_) {
        h_rule_ab16[r.rank] = (static_cast<std::uint32_t>(r.id_a) << 16) |
                              static_cast<std::uint32_t>(r.id_b);
        const auto rk16 = static_cast<std::uint16_t>(r.rank);
        if (rk16 < h_min_right16[r.id_b]) h_min_right16[r.id_b] = rk16;
        if (rk16 < h_min_left16[r.id_a])  h_min_left16[r.id_a]  = rk16;
      }
    }
    for (std::size_t tid = 0; tid < V; ++tid) {
      h_min_use32[tid] = std::min(h_min_left32[tid], h_min_right32[tid]);
      if (use_compact_) {
        h_min_use16[tid] = std::min(h_min_left16[tid], h_min_right16[tid]);
      }
    }

    // Build 16x16 Shared-Memory Wave-0 Dimer Seed LUT (codes 0..14 = top 15 single-byte tokens)
    std::vector<std::int32_t> seed_class_tok;
    seed_class_tok.reserve(15);
    auto try_add_seed_tok = [&](std::int32_t tid) {
      if (tid < 0 || tid >= static_cast<std::int32_t>(V) || tid == safe_unmapped_id) return;
      if (seed_class_tok.size() >= 15) return;
      for (std::int32_t existing : seed_class_tok) {
        if (existing == tid) return;
      }
      seed_class_tok.push_back(tid);
    };
    const std::uint8_t priority_bytes[] = {
        'A', 'C', 'G', 'T', 'N',
        'a', 'c', 'g', 't', 'n',
        0xE2u, 0x96u, 0x81u, '_', '-'
    };
    for (std::uint8_t pb : priority_bytes) {
      try_add_seed_tok(lut32[pb]);
    }
    for (const auto& r : vocab_.rules) {
      if (seed_class_tok.size() >= 15) break;
      if (vocab_.id_to_token[r.id_a].size() == 1) try_add_seed_tok(r.id_a);
      if (vocab_.id_to_token[r.id_b].size() == 1) try_add_seed_tok(r.id_b);
    }
    std::vector<std::uint8_t> h_seed_code(256, 15u);
    for (int b = 0; b < 256; ++b) {
      for (std::size_t c = 0; c < seed_class_tok.size(); ++c) {
        if (lut32[b] == seed_class_tok[c]) {
          h_seed_code[b] = static_cast<std::uint8_t>(c);
          break;
        }
      }
    }
    std::vector<std::uint64_t> h_seed_lut64(
        256, static_cast<std::uint64_t>(NO_MERGE32) << 32);
    for (auto it = vocab_.rules.rbegin(); it != vocab_.rules.rend(); ++it) {
      int c0 = -1, c1 = -1;
      for (std::size_t c = 0; c < seed_class_tok.size(); ++c) {
        if (it->id_a == seed_class_tok[c]) c0 = static_cast<int>(c);
        if (it->id_b == seed_class_tok[c]) c1 = static_cast<int>(c);
      }
      if (c0 >= 0 && c1 >= 0) {
        h_seed_lut64[(c0 << 4) | c1] =
            (static_cast<std::uint64_t>(it->rank) << 32) |
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(it->new_id));
      }
    }
    DNATOK_CHECK_CUDA(cudaMalloc(&d_seed_code_, 256 * sizeof(std::uint8_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_seed_code_, h_seed_code.data(),
                                 256 * sizeof(std::uint8_t),
                                 cudaMemcpyHostToDevice));
    DNATOK_CHECK_CUDA(cudaMalloc(&d_seed_lut64_, 256 * sizeof(std::uint64_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_seed_lut64_, h_seed_lut64.data(),
                                 256 * sizeof(std::uint64_t),
                                 cudaMemcpyHostToDevice));

    DNATOK_CHECK_CUDA(cudaMalloc(&d_sym_bits_, h_sym_bits.size() * sizeof(std::uint32_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_sym_bits_, h_sym_bits.data(),
                                 h_sym_bits.size() * sizeof(std::uint32_t),
                                 cudaMemcpyHostToDevice));

    DNATOK_CHECK_CUDA(cudaMalloc(&d_rule_ab32_, h_rule_ab32.size() * sizeof(std::uint64_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_rule_ab32_, h_rule_ab32.data(),
                                 h_rule_ab32.size() * sizeof(std::uint64_t),
                                 cudaMemcpyHostToDevice));
    DNATOK_CHECK_CUDA(cudaMalloc(&d_min_right32_, V * sizeof(std::uint32_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_min_right32_, h_min_right32.data(),
                                 V * sizeof(std::uint32_t),
                                 cudaMemcpyHostToDevice));
    DNATOK_CHECK_CUDA(cudaMalloc(&d_min_left32_, V * sizeof(std::uint32_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_min_left32_, h_min_left32.data(),
                                 V * sizeof(std::uint32_t),
                                 cudaMemcpyHostToDevice));
    DNATOK_CHECK_CUDA(cudaMalloc(&d_min_use32_, V * sizeof(std::uint32_t)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_min_use32_, h_min_use32.data(),
                                 V * sizeof(std::uint32_t),
                                 cudaMemcpyHostToDevice));

    int log2_m = 6;
    while ((1ULL << log2_m) < static_cast<std::size_t>(vocab_.rules.size() * 2 + 16)) {
      ++log2_m;
    }
    const std::size_t cap = 1ULL << log2_m;
    table_mask_           = static_cast<std::uint32_t>(cap - 1);
    table_shift32_        = static_cast<std::uint32_t>(32 - log2_m);
    table_shift64_        = static_cast<std::uint32_t>(64 - log2_m);

    if (use_compact_) {
      std::vector<std::uint64_t> h_tbl(cap, EMPTY_SLOT64);
      for (const auto& r : vocab_.rules) {
        const std::uint32_t k = (static_cast<std::uint32_t>(r.id_a) << 16) |
                                static_cast<std::uint32_t>(r.id_b);
        const std::uint32_t val = (static_cast<std::uint32_t>(r.rank) << 16) |
                                  static_cast<std::uint32_t>(r.new_id);
        std::uint32_t slot = ((k ^ (k >> 16)) * 2654435769u) >> table_shift32_;
        while (h_tbl[slot] != EMPTY_SLOT64) {
          slot = (slot + 1u) & table_mask_;
        }
        h_tbl[slot] = (static_cast<std::uint64_t>(k) << 32) |
                      static_cast<std::uint64_t>(val);
      }
      DNATOK_CHECK_CUDA(cudaMalloc(&d_compact_table_, cap * sizeof(std::uint64_t)));
      DNATOK_CHECK_CUDA(cudaMemcpy(d_compact_table_, h_tbl.data(),
                                   cap * sizeof(std::uint64_t),
                                   cudaMemcpyHostToDevice));

      DNATOK_CHECK_CUDA(cudaMalloc(&d_rule_ab_, h_rule_ab16.size() * sizeof(std::uint32_t)));
      DNATOK_CHECK_CUDA(cudaMemcpy(d_rule_ab_, h_rule_ab16.data(),
                                   h_rule_ab16.size() * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice));
      DNATOK_CHECK_CUDA(cudaMalloc(&d_min_right_rule_, V * sizeof(std::uint16_t)));
      DNATOK_CHECK_CUDA(cudaMemcpy(d_min_right_rule_, h_min_right16.data(),
                                   V * sizeof(std::uint16_t),
                                   cudaMemcpyHostToDevice));
      DNATOK_CHECK_CUDA(cudaMalloc(&d_min_left_rule_, V * sizeof(std::uint16_t)));
      DNATOK_CHECK_CUDA(cudaMemcpy(d_min_left_rule_, h_min_left16.data(),
                                   V * sizeof(std::uint16_t),
                                   cudaMemcpyHostToDevice));
      DNATOK_CHECK_CUDA(cudaMalloc(&d_min_use16_, V * sizeof(std::uint16_t)));
      DNATOK_CHECK_CUDA(cudaMemcpy(d_min_use16_, h_min_use16.data(),
                                   V * sizeof(std::uint16_t),
                                   cudaMemcpyHostToDevice));
    }

    // Build flat substring->id table for BOTH compact AND wide (V > 65,535) vocabularies!
    int log2_s = 6;
    while ((1ULL << log2_s) < (V * 2 + 16)) ++log2_s;
    const std::size_t str_cap = 1ULL << log2_s;
    str_mask_  = static_cast<std::uint32_t>(str_cap - 1);
    str_shift_ = static_cast<std::uint32_t>(64 - log2_s);

    std::vector<SubstrSlot> h_str_tbl(
        str_cap, SubstrSlot{0xFFFFFFFFFFFFFFFFULL, 0u, 0u, 0u, 0u});
    std::vector<std::uint8_t> h_pool;
    h_pool.reserve(V * 8);

    for (std::size_t tid = 0; tid < V; ++tid) {
      if (static_cast<std::int32_t>(tid) == safe_unmapped_id) continue;
      if (h_min_left32[tid] == NO_MERGE32 && h_min_right32[tid] == NO_MERGE32) continue;
      const std::string& s = vocab_.id_to_token[tid];
      if (s.empty() || s.size() > 65534) continue;
      const auto off = static_cast<std::uint32_t>(h_pool.size());
      h_pool.insert(h_pool.end(), s.begin(), s.end());
      const std::uint64_t h = fnv1a_64_masked(
          reinterpret_cast<const std::uint8_t*>(s.data()),
          static_cast<int>(s.size()), false);
      std::uint32_t slot =
          static_cast<std::uint32_t>((h * 11400714819323198485ULL) >> str_shift_);
      while (h_str_tbl[slot].hash != 0xFFFFFFFFFFFFFFFFULL) {
        slot = (slot + 1u) & str_mask_;
      }
      h_str_tbl[slot] = SubstrSlot{
          h, off, static_cast<std::uint32_t>(tid),
          static_cast<std::uint16_t>(s.size()), 0u};
    }
    if (h_pool.empty()) h_pool.push_back(0u);
    DNATOK_CHECK_CUDA(cudaMalloc(&d_str_table_, str_cap * sizeof(SubstrSlot)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_str_table_, h_str_tbl.data(),
                                 str_cap * sizeof(SubstrSlot),
                                 cudaMemcpyHostToDevice));
    DNATOK_CHECK_CUDA(cudaMalloc(&d_str_pool_, h_pool.size()));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_str_pool_, h_pool.data(),
                                 h_pool.size(),
                                 cudaMemcpyHostToDevice));

    std::vector<MergeSlot128> h_wide(
        cap, MergeSlot128{0xFFFFFFFFFFFFFFFFULL, 0ULL});
    for (const auto& r : vocab_.rules) {
      const std::uint64_t k =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.id_a)) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.id_b));
      const std::uint64_t val =
          (static_cast<std::uint64_t>(r.rank) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.new_id));
      std::uint64_t mix = k ^ (k >> 33);
      mix *= 0xff51afd7ed558ccdULL;
      mix ^= (mix >> 33);
      std::uint32_t slot = static_cast<std::uint32_t>(mix >> table_shift64_);
      while (h_wide[slot].key != 0xFFFFFFFFFFFFFFFFULL) {
        slot = (slot + 1u) & table_mask_;
      }
      h_wide[slot] = MergeSlot128{k, val};
    }
    DNATOK_CHECK_CUDA(cudaMalloc(&d_wide_table_, cap * sizeof(MergeSlot128)));
    DNATOK_CHECK_CUDA(cudaMemcpy(d_wide_table_, h_wide.data(),
                                 cap * sizeof(MergeSlot128),
                                 cudaMemcpyHostToDevice));
  }

  ~DNATokBPE() {
    for (auto& s : ring_) s.destroy();
    if (h_halo_meta_pinned_) {
      cudaFreeHost(h_halo_meta_pinned_);
      h_halo_meta_pinned_ = nullptr;
      d_halo_meta_mapped_ = nullptr;
    }
    auto safe_free = [](void* ptr) {
      if (ptr) cudaFree(ptr);
    };
    safe_free(d_byte_to_id32_);
    safe_free(d_byte_to_id16_);
    safe_free(d_sym_bits_);
    safe_free(d_compact_table_);
    safe_free(d_wide_table_);
    safe_free(d_rule_ab_);
    safe_free(d_min_right_rule_);
    safe_free(d_min_left_rule_);
    safe_free(d_min_use16_);
    safe_free(d_rule_ab32_);
    safe_free(d_min_right32_);
    safe_free(d_min_left32_);
    safe_free(d_min_use32_);
    safe_free(d_seed_code_);
    safe_free(d_seed_lut64_);
    safe_free(d_str_table_);
    safe_free(d_str_pool_);
  }

  std::int32_t vocab_size() const {
    return static_cast<std::int32_t>(vocab_.id_to_token.size());
  }

  const std::string& id_to_token(std::int32_t id) const {
    if (id < 0 || id >= static_cast<std::int32_t>(vocab_.id_to_token.size())) {
      throw std::out_of_range("id out of range");
    }
    return vocab_.id_to_token[id];
  }

  void set_halo_multi_sm(bool enabled) {
    enable_halo_multi_sm_ = enabled;
  }

  // Configure C++ normalizer + pre-tokenizer barrier pipeline + GPU remap table once at setup!
  void configure_pipeline(
      const std::vector<std::tuple<int, int, int, std::string, std::string>>& norm_spec,
      int pretok_mode,
      int pretok_delim_byte,
      torch::Tensor remap_cpu,
      std::int64_t pad_id) {
    c10::cuda::CUDAGuard device_guard(device_id_);
    norm_ops_.clear();
    for (const auto& tup : norm_spec) {
      NormOp op;
      op.type    = std::get<0>(tup);
      op.strip_l = (std::get<1>(tup) != 0);
      op.strip_r = (std::get<2>(tup) != 0);
      op.min_n   = std::get<1>(tup);
      op.pat     = std::get<3>(tup);
      op.content = std::get<4>(tup);
      norm_ops_.push_back(std::move(op));
    }
    pretok_mode_  = pretok_mode;
    pretok_delim_ = static_cast<std::uint8_t>(pretok_delim_byte & 0x7F);
    pad_id_       = pad_id;
    remap_cuda_   = remap_cpu.to(torch::Device(torch::kCUDA, device_id_), torch::kInt64).contiguous();
    pipeline_configured_ = true;
  }

  // Fast end-to-end C++ PyUnicode_IS_ASCII -> Warp-Halo GPU BPE -> Fused Remap+Pad+Mask!
  // Returns (ids[B, max_len] int64 cuda, mask[B, max_len] int64 cuda, ok_ascii_flag).
  // When fixed_max_cols > 0 (e.g. async dual-stream prefetcher), executes with ZERO host sync!
  std::tuple<torch::Tensor, torch::Tensor, bool>
  encode_py_batch(pybind11::sequence py_seqs, bool left_pad, int fixed_max_cols = 0) {
    if (!pipeline_configured_) {
      throw std::runtime_error("configure_pipeline() must be called before encode_py_batch()");
    }
    c10::cuda::CUDAGuard device_guard(device_id_);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id_).stream();

    const int B = static_cast<int>(pybind11::len(py_seqs));
    auto dev_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_id_);
    if (B == 0) {
      return {torch::empty({0, 0}, dev_i64), torch::empty({0, 0}, dev_i64), true};
    }

    // 1. Validate PyUnicode_IS_ASCII(obj) across all B strings (CE 1E: rejects Latin-1 >=0x80)
    std::vector<const char*> raw_ptrs(B, nullptr);
    std::vector<std::size_t> raw_lens(B, 0);
    std::int64_t approx_bytes = 0;

    PyObject* seq_obj = py_seqs.ptr();
    const bool is_fast_seq = PyList_CheckExact(seq_obj) || PyTuple_CheckExact(seq_obj);

    for (int i = 0; i < B; ++i) {
      PyObject* item = is_fast_seq
          ? (PyList_CheckExact(seq_obj) ? PyList_GET_ITEM(seq_obj, i)
                                        : PyTuple_GET_ITEM(seq_obj, i))
          : py_seqs[i].ptr();
      if (!PyUnicode_Check(item) || !PyUnicode_IS_ASCII(item)) {
        return {torch::Tensor(), torch::Tensor(), false};
      }
      raw_ptrs[i] = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(item));
      raw_lens[i] = static_cast<std::size_t>(PyUnicode_GET_LENGTH(item));
      approx_bytes += static_cast<std::int64_t>(raw_lens[i]);
    }

    HostArenaSlot& slot = ring_[ring_cursor_++ & 3];
    slot.init_event();
    DNATOK_CHECK_CUDA(cudaEventSynchronize(slot.done_ev));
    slot.ensure_offs(static_cast<std::size_t>(B + 1));

    int T_max = 0;
    std::int64_t total_bytes = 0;

    bool use_direct_raw_copy = norm_ops_.empty() && (pretok_mode_ == PRETOK_NONE);
    if (!use_direct_raw_copy && norm_ops_.empty()) {
      // Fast pure-sequence scan: for DNABERT-2, DNABERT-S, GROVER, GenomeOcean,
      // Mistral-DNA, Omni-DNA (norm=None, pre_tokenizer=Whitespace/Split),
      // >99.9% of genomic batches contain zero whitespace/punctuation barriers!
      bool all_pure = true;
      const int pm = pretok_mode_;
      const std::uint8_t pd = pretok_delim_;
      for (int i = 0; i < B && all_pure; ++i) {
        const auto* u = reinterpret_cast<const std::uint8_t*>(raw_ptrs[i]);
        const std::size_t sz = raw_lens[i];
        std::uint8_t bad = 0;
        if (pm == PRETOK_WHITESPACE) {
          for (std::size_t j = 0; j < sz; ++j) {
            bad |= static_cast<std::uint8_t>(!is_ascii_word(u[j]));
          }
        } else if (pm == PRETOK_WHITESPACE_SPL) {
          for (std::size_t j = 0; j < sz; ++j) {
            bad |= static_cast<std::uint8_t>(is_ascii_ws(u[j]));
          }
        } else if (pm == PRETOK_SPLIT_REMOVED || pm == PRETOK_SPLIT_ISOLATED) {
          for (std::size_t j = 0; j < sz; ++j) {
            bad |= static_cast<std::uint8_t>(u[j] == pd);
          }
        }
        if (bad != 0) all_pure = false;
      }
      if (all_pure) {
        use_direct_raw_copy = true;
      }
    }

    if (use_direct_raw_copy) {
      slot.h_offs[0] = 0;
      for (int i = 0; i < B; ++i) {
        const int sz = static_cast<int>(raw_lens[i]);
        if (sz > T_max) T_max = sz;
        total_bytes += sz;
        slot.h_offs[i + 1] = total_bytes;
      }
      slot.ensure_bytes(static_cast<std::size_t>(std::max<std::int64_t>(1, total_bytes)));
      #ifdef _OPENMP
      const int n_omp = is_integrated_ ? 4 : 8;
      #pragma omp parallel for num_threads(n_omp) if(total_bytes >= 262144 && B >= 8)
      #endif
      for (int i = 0; i < B; ++i) {
        const std::size_t sz = raw_lens[i];
        if (sz > 0) {
          std::memcpy(slot.h_bytes + slot.h_offs[i], raw_ptrs[i], sz);
        }
      }
    } else {
      // Release GIL and transform in parallel C++17 reusing persistent staged_rows_ buffers!
      if (static_cast<int>(staged_rows_.size()) < B) {
        staged_rows_.resize(B);
      }
      {
        pybind11::gil_scoped_release release_gil;
        #ifdef _OPENMP
        const int n_omp = is_integrated_ ? 4 : 8;
        #pragma omp parallel num_threads(n_omp) if(approx_bytes >= 262144 && B >= 8)
        #endif
        {
          std::string sc_a, sc_b;
          #ifdef _OPENMP
          #pragma omp for schedule(static)
          #endif
          for (int i = 0; i < B; ++i) {
            transform_and_pack_barriers(
                raw_ptrs[i], raw_lens[i], norm_ops_, pretok_mode_, pretok_delim_,
                sc_a, sc_b, staged_rows_[i]);
          }
        }
      }
      slot.h_offs[0] = 0;
      for (int i = 0; i < B; ++i) {
        const int sz = static_cast<int>(staged_rows_[i].size());
        if (sz > T_max) T_max = sz;
        total_bytes += sz;
        slot.h_offs[i + 1] = total_bytes;
      }
      slot.ensure_bytes(static_cast<std::size_t>(std::max<std::int64_t>(1, total_bytes)));
      for (int i = 0; i < B; ++i) {
        const std::size_t sz = staged_rows_[i].size();
        if (sz > 0) {
          std::memcpy(slot.h_bytes + slot.h_offs[i], staged_rows_[i].data(), sz);
        }
      }
    }

    if (T_max == 0) {
      DNATOK_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
      return {torch::empty({B, 0}, dev_i64), torch::empty({B, 0}, dev_i64), true};
    }

    const int out_cols_cap = std::max(1, T_max);
    const bool has_barriers = !use_direct_raw_copy && (pretok_mode_ != PRETOK_NONE);

    // Reset device scalars [0]=gap_seq_count, [1]=batch_max_len in mapped slot
    slot.h_scalars[0] = 0;
    slot.h_scalars[1] = 0;
    std::int32_t* d_gap_cnt = slot.d_scalars;
    std::int32_t* d_max_len = slot.d_scalars + 1;
    if (!is_integrated_) {
      ensure_scalar_workspace();
      DNATOK_CHECK_CUDA(cudaMemsetAsync(ws_dev_scalars_.data_ptr<std::int32_t>(), 0,
                                        2 * sizeof(std::int32_t), stream));
      d_gap_cnt = ws_dev_scalars_.data_ptr<std::int32_t>();
      d_max_len = d_gap_cnt + 1;
    }

    dispatch_core_bpe(slot, B, T_max, total_bytes, out_cols_cap,
                      has_barriers, /*zero_tail=*/false, d_gap_cnt, d_max_len, stream);

    int final_cols = fixed_max_cols;
    if (final_cols <= 0) {
      // Single 4-byte scalar sync to obtain exact batch max_len for 2D PyTorch TensorImpl::sizes_
      if (!is_integrated_) {
        DNATOK_CHECK_CUDA(cudaMemcpyAsync(&slot.h_scalars[1], d_max_len, sizeof(std::int32_t),
                                          cudaMemcpyDeviceToHost, stream));
      }
      DNATOK_CHECK_CUDA(cudaStreamSynchronize(stream));
      final_cols = static_cast<int>(slot.h_scalars[1]);
    }

    if (final_cols <= 0) {
      DNATOK_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
      return {torch::empty({B, 0}, dev_i64), torch::empty({B, 0}, dev_i64), true};
    }

    torch::Tensor out_ids  = torch::empty({B, final_cols}, dev_i64);
    torch::Tensor out_mask = torch::empty({B, final_cols}, dev_i64);
    const int out_stride = static_cast<int>(ws_out_tokens_.size(1));
    dim3 grid_ep((final_cols + 255) / 256, B);
    bpe_remap_pad_mask_kernel<<<grid_ep, 256, 0, stream>>>(
        ws_out_tokens_.data_ptr<std::int32_t>(),
        out_stride,
        ws_out_lengths_.data_ptr<std::int32_t>(),
        remap_cuda_.data_ptr<std::int64_t>(),
        pad_id_,
        left_pad,
        B,
        final_cols,
        out_ids.data_ptr<std::int64_t>(),
        out_mask.data_ptr<std::int64_t>());

    DNATOK_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
    DNATOK_CHECK_CUDA(cudaGetLastError());
    return {out_ids, out_mask, true};
  }

  // Backward-compatible raw byte-string API
  std::pair<torch::Tensor, torch::Tensor>
  tokenize_batch(const std::vector<std::string>& texts) {
    c10::cuda::CUDAGuard device_guard(device_id_);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id_).stream();

    const int B = static_cast<int>(texts.size());
    auto dev_opts_i32 =
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id_);
    if (B == 0) {
      return {torch::empty({0, 0}, dev_opts_i32),
              torch::empty({0}, dev_opts_i32)};
    }

    int T_max = 0;
    std::int64_t total_bytes = 0;
    for (int i = 0; i < B; ++i) {
      const int sz = static_cast<int>(texts[i].size());
      if (sz > T_max) T_max = sz;
      total_bytes += static_cast<std::int64_t>(sz);
    }
    const int out_cols = std::max(1, T_max);

    HostArenaSlot& slot = ring_[ring_cursor_++ & 3];
    slot.init_event();
    DNATOK_CHECK_CUDA(cudaEventSynchronize(slot.done_ev));
    slot.ensure_bytes(static_cast<std::size_t>(std::max<std::int64_t>(1, total_bytes)));
    slot.ensure_offs(static_cast<std::size_t>(B + 1));

    std::int64_t cur = 0;
    slot.h_offs[0] = 0;
    for (int i = 0; i < B; ++i) {
      const std::size_t sz = texts[i].size();
      if (sz > 0) {
        std::memcpy(slot.h_bytes + cur, texts[i].data(), sz);
      }
      cur += static_cast<std::int64_t>(sz);
      slot.h_offs[i + 1] = cur;
    }

    slot.h_scalars[0] = 0;
    slot.h_scalars[1] = 0;
    std::int32_t* d_gap_cnt = slot.d_scalars;
    std::int32_t* d_max_len = slot.d_scalars + 1;
    if (!is_integrated_) {
      ensure_scalar_workspace();
      DNATOK_CHECK_CUDA(cudaMemsetAsync(ws_dev_scalars_.data_ptr<std::int32_t>(), 0,
                                        2 * sizeof(std::int32_t), stream));
      d_gap_cnt = ws_dev_scalars_.data_ptr<std::int32_t>();
      d_max_len = d_gap_cnt + 1;
    }

    dispatch_core_bpe(slot, B, T_max, total_bytes, out_cols,
                      /*has_barriers=*/false, /*zero_tail=*/true,
                      d_gap_cnt, d_max_len, stream);

    DNATOK_CHECK_CUDA(cudaEventRecord(slot.done_ev, stream));
    DNATOK_CHECK_CUDA(cudaGetLastError());

    return {ws_out_tokens_.narrow(0, 0, B).narrow(1, 0, out_cols),
            ws_out_lengths_.narrow(0, 0, B)};
  }

private:
  void dispatch_core_bpe(HostArenaSlot& slot,
                         int B, int T_max, std::int64_t total_bytes, int out_cols,
                         bool has_barriers, bool zero_tail,
                         std::int32_t* d_gap_cnt, std::int32_t* d_max_len,
                         cudaStream_t stream) {
    const std::uint8_t* d_bytes_ptr = nullptr;
    const std::int64_t* d_offs_ptr  = nullptr;

    if (is_integrated_) {
      d_bytes_ptr = slot.d_bytes;
      d_offs_ptr  = slot.d_offs;
    } else {
      ensure_discrete_input(total_bytes, B + 1);
      if (total_bytes > 0) {
        DNATOK_CHECK_CUDA(cudaMemcpyAsync(
            ws_dev_bytes_.data_ptr<std::uint8_t>(), slot.h_bytes,
            static_cast<std::size_t>(total_bytes),
            cudaMemcpyHostToDevice, stream));
      }
      DNATOK_CHECK_CUDA(cudaMemcpyAsync(
          ws_dev_offs_.data_ptr<std::int64_t>(), slot.h_offs,
          static_cast<std::size_t>(B + 1) * sizeof(std::int64_t),
          cudaMemcpyHostToDevice, stream));
      d_bytes_ptr = ws_dev_bytes_.data_ptr<std::uint8_t>();
      d_offs_ptr  = ws_dev_offs_.data_ptr<std::int64_t>();
    }

    ensure_output_workspace(B, out_cols);
    const int out_stride = static_cast<int>(ws_out_tokens_.size(1));

    // Occupancy-aware multi-tier Wavefront GPU BPE dispatch (when enable_halo_multi_sm_ == true):
    //   1. Wide-vocabulary (`!use_compact_`, V > 65,534) or ultra-large short-read batches
    //      (`T_max <= 256 && B >= num_sms_ * 64`): 1-warp-per-sequence Wavefront engine
    //      (`launch_warp_direct`, IPT in {8, 16, 32}, 0 __syncthreads(), 3-ballot (x, v, f) monoid).
    //   2. Zero-halo 1-CTA-per-sequence (8 warps/seq, IPT in {2, 4, 8, 16, 32}) Wavefront SRAM DLL
    //      (`launch_sram_tier`, H_dyn + WavefrontMonoidOp + 16x16 Wave-0 Seed LUT) for all compact
    //      vocabularies up to `T_max <= 4,160` (covering 4,096-bp contigs plus UTF-8 `▁` prefix bytes
    //      with 1 kernel launch and zero halo/stitch overhead, and up to `8,192` bp when H=64 and B>=2).
    //   3. Multi-SM overlapping warp-halo windows (`run_warp_halo_multi_sm`, adaptive IPT in {8, 16})
    //      for all long contigs (`T_max > max_zero_halo_T` up to 131+ kbp, and wide-vocab `T_max > 1024`).
    if (enable_halo_multi_sm_) {
      if (!use_compact_) {
        if (T_max <= 1024) {
          launch_warp_direct(d_bytes_ptr, d_offs_ptr, B, T_max, has_barriers,
                             out_stride, d_max_len, zero_tail, stream);
        } else {
          run_warp_halo_multi_sm(slot, d_bytes_ptr, d_offs_ptr, B, T_max,
                                 has_barriers, out_stride, d_gap_cnt, d_max_len,
                                 zero_tail, stream);
        }
        return;
      }
      if (T_max <= 256 && B >= num_sms_ * 64) {
        launch_warp_direct(d_bytes_ptr, d_offs_ptr, B, T_max, has_barriers,
                           out_stride, d_max_len, zero_tail, stream);
        return;
      }
      const int max_zero_halo_T =
          supports_sram_8192_
              ? ((vocab_.max_operand_len > 32 && B >= 2) ? 8192 : 4160)
              : 4096;
      if (T_max <= max_zero_halo_T) {
        launch_sram_tier(d_bytes_ptr, d_offs_ptr, B, T_max, has_barriers,
                         ws_out_tokens_.data_ptr<std::int32_t>(),
                         ws_out_lengths_.data_ptr<std::int32_t>(),
                         out_stride, d_max_len, zero_tail, stream);
        return;
      }
      run_warp_halo_multi_sm(slot, d_bytes_ptr, d_offs_ptr, B, T_max,
                             has_barriers, out_stride, d_gap_cnt, d_max_len,
                             zero_tail, stream);
      return;
    }

    // Single-block ablation fallback (when enable_halo_multi_sm_ == false)
    const int max_sram_T = supports_sram_8192_ ? 8192 : 4096;
    if (use_compact_ && T_max <= max_sram_T) {
      launch_sram_tier(d_bytes_ptr, d_offs_ptr, B, T_max, has_barriers,
                       ws_out_tokens_.data_ptr<std::int32_t>(),
                       ws_out_lengths_.data_ptr<std::int32_t>(),
                       out_stride, d_max_len, zero_tail, stream);
    } else {
      run_global_fallback(d_bytes_ptr, d_offs_ptr, B, T_max, has_barriers,
                          ws_out_tokens_.data_ptr<std::int32_t>(),
                          ws_out_lengths_.data_ptr<std::int32_t>(),
                          out_stride, d_max_len, zero_tail, stream);
    }
  }

  template <int IPT, int IPT_SHIFT>
  void launch_warp_direct_typed(const std::uint8_t* d_bytes_ptr,
                                const std::int64_t* d_offs_ptr,
                                int B, bool has_barriers,
                                int out_stride, std::int32_t* d_max_len,
                                bool zero_tail, int max_warps_cap,
                                cudaStream_t stream) {
    constexpr int PAD_W = 32 * (IPT + 1);
    const int target_blocks = std::max(1, num_sms_ * 3);
    const int warps_per_cta = std::clamp((B + target_blocks - 1) / target_blocks, 1, max_warps_cap);
    const int num_blocks    = (B + warps_per_cta - 1) / warps_per_cta;
    const dim3 grid(num_blocks);
    const dim3 block(warps_per_cta * 32);

    if (use_compact_) {
      using SmT = WarpBpeSmem<std::uint16_t, std::uint16_t, true, false, PAD_W>;
      const int smem = warps_per_cta * static_cast<int>(sizeof(SmT));
      bpe_warp_unified_kernel<std::uint16_t, std::uint16_t, true, false, IPT, IPT_SHIFT>
          <<<grid, block, smem, stream>>>(
              d_compact_table_, d_wide_table_, table_shift32_, table_mask_,
              d_sym_bits_, d_rule_ab_, d_rule_ab32_,
              d_min_right_rule_, d_min_left_rule_, d_min_use16_,
              d_seed_code_, d_seed_lut64_,
              d_str_table_, str_shift_, str_mask_, d_str_pool_,
              vocab_.max_operand_len,
              d_bytes_ptr, d_offs_ptr, d_byte_to_id16_, has_barriers, B,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
              ws_out_tokens_.data_ptr<std::int32_t>(),
              ws_out_lengths_.data_ptr<std::int32_t>(),
              out_stride, d_max_len, zero_tail);
    } else {
      using SmT = WarpBpeSmem<std::int32_t, std::uint32_t, false, false, PAD_W>;
      const int smem = warps_per_cta * static_cast<int>(sizeof(SmT));
      bpe_warp_unified_kernel<std::int32_t, std::uint32_t, false, false, IPT, IPT_SHIFT>
          <<<grid, block, smem, stream>>>(
              d_compact_table_, d_wide_table_, table_shift64_, table_mask_,
              d_sym_bits_, d_rule_ab_, d_rule_ab32_,
              d_min_right32_, d_min_left32_, d_min_use32_,
              d_seed_code_, d_seed_lut64_,
              d_str_table_, str_shift_, str_mask_, d_str_pool_,
              vocab_.max_operand_len,
              d_bytes_ptr, d_offs_ptr, d_byte_to_id32_, has_barriers, B,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
              ws_out_tokens_.data_ptr<std::int32_t>(),
              ws_out_lengths_.data_ptr<std::int32_t>(),
              out_stride, d_max_len, zero_tail);
    }
  }

  void launch_warp_direct(const std::uint8_t* d_bytes_ptr,
                          const std::int64_t* d_offs_ptr,
                          int B, int T_max, bool has_barriers,
                          int out_stride, std::int32_t* d_max_len,
                          bool zero_tail, cudaStream_t stream) {
    if (T_max <= 256) {
      launch_warp_direct_typed<8, 3>(d_bytes_ptr, d_offs_ptr, B, has_barriers,
                                     out_stride, d_max_len, zero_tail, 8, stream);
    } else if (T_max <= 512) {
      launch_warp_direct_typed<16, 4>(d_bytes_ptr, d_offs_ptr, B, has_barriers,
                                      out_stride, d_max_len, zero_tail, 4, stream);
    } else {
      launch_warp_direct_typed<32, 5>(d_bytes_ptr, d_offs_ptr, B, has_barriers,
                                      out_stride, d_max_len, zero_tail,
                                      use_compact_ ? 3 : 2, stream);
    }
  }

  void run_warp_halo_multi_sm(HostArenaSlot& slot,
                              const std::uint8_t* d_bytes_ptr,
                              const std::int64_t* d_offs_ptr,
                              int B, int T_max, bool has_barriers,
                              int out_stride,
                              std::int32_t* d_gap_cnt,
                              std::int32_t* d_max_len,
                              bool zero_tail,
                              cudaStream_t stream) {
    // Adaptive warp-halo window sizing (IPT=8 / MAX_CHUNK_T=256 vs IPT=16 / MAX_CHUNK_T=512):
    //   - When total work spans >= 2*num_sms_ chunks at 512-byte width, use MAX_CHUNK_T=512
    //     (W=448 for H=32 [14% halo!], W=384 for H=64 [33% halo vs 100% previously!]).
    //   - When B is small and T_max is moderate (e.g. 1 x 4096), use MAX_CHUNK_T=256
    //     (W=128..192) to expose fine-grained chunk parallelism across all SMs.
    const int HALO  = (vocab_.max_operand_len <= 32) ? 32 : 64;
    const int W512  = 512 - 2 * HALO;  // 448 (H=32) or 384 (H=64)
    const bool use_wide_chunk =
        (B * ((T_max + W512 - 1) / W512) >= num_sms_ * 2);
    const int MAX_CHUNK_T = use_wide_chunk ? 512 : 256;
    int W = use_wide_chunk ? W512 : ((HALO == 32) ? 192 : 128);
    if (!use_wide_chunk && HALO == 32 && B * ((T_max + 191) / 192) < num_sms_ * 4) {
      W = 128;
    }

    std::vector<std::int32_t> h_seq_cstart(B, 0);
    std::vector<std::int32_t> h_seq_ccount(B, 0);
    std::vector<std::int32_t> h_c_seq;
    std::vector<std::int32_t> h_c_Lm;
    std::vector<std::int32_t> h_c_Rm;
    const int est_chunks = B * ((T_max + W - 1) / W + 1);
    h_c_seq.reserve(est_chunks);
    h_c_Lm.reserve(est_chunks);
    h_c_Rm.reserve(est_chunks);

    for (int b = 0; b < B; ++b) {
      const std::int64_t s_off = slot.h_offs[b];
      const int L = static_cast<int>(slot.h_offs[b + 1] - s_off);
      h_seq_cstart[b] = static_cast<std::int32_t>(h_c_seq.size());
      if (L <= 0) {
        h_seq_ccount[b] = 0;
        continue;
      }
      if (L <= MAX_CHUNK_T) {
        // Whole sequence fits in a single zero-halo warp!
        h_seq_ccount[b] = 1;
        h_c_seq.push_back(b);
        h_c_Lm.push_back(0);
        h_c_Rm.push_back(L);
        continue;
      }

      // Partition [0, L) into overlapping warp windows, snapping seams to Bit-7 barriers when present!
      const std::uint8_t* s_ptr = slot.h_bytes + s_off;
      int core_L = 0;
      int count_b = 0;
      while (core_L < L) {
        int core_R = std::min(L, core_L + W);
        if (core_R < L && has_barriers) {
          // Barrier-snapped seam search in [core_R - HALO/2, min(L - 1, core_R + HALO/2)]
          const int snap_lo = std::max(core_L + 32, core_R - (HALO >> 1));
          const int snap_hi = std::min(L - 1, core_R + (HALO >> 1));
          for (int k = snap_lo; k <= snap_hi; ++k) {
            if ((s_ptr[k - 1] & 0x80u) != 0u) {
              core_R = k;
              break;
            }
          }
        }
        const int left_h  = (core_L > 0 && !(has_barriers && ((s_ptr[core_L - 1] & 0x80u) != 0u))) ? HALO : 0;
        const int right_h = (core_R < L && !(has_barriers && ((s_ptr[core_R - 1] & 0x80u) != 0u))) ? HALO : 0;
        int Lm = std::max(0, core_L - left_h);
        int Rm = std::min(L, core_R + right_h);
        if (Rm - Lm > MAX_CHUNK_T) {
          Rm = Lm + MAX_CHUNK_T;
          core_R = std::min(L, Rm - right_h);
        }
        h_c_seq.push_back(b);
        h_c_Lm.push_back(Lm);
        h_c_Rm.push_back(Rm);
        ++count_b;
        core_L = core_R;
      }
      h_seq_ccount[b] = count_b;
    }

    const int num_chunks = static_cast<int>(h_c_seq.size());
    if (num_chunks == 0) {
      if (zero_tail) {
        ws_out_tokens_.narrow(0, 0, B).narrow(1, 0, out_stride).zero_();
      }
      ws_out_lengths_.narrow(0, 0, B).zero_();
      return;
    }

    ensure_halo_workspace(B, num_chunks, MAX_CHUNK_T);
    const int chunk_stride = static_cast<int>(ws_chunk_toks_.size(1));

    // Stage lightweight chunk metadata into persistent mapped host buffer (zero per-call cudaHostAlloc!)
    const std::size_t meta_elems = static_cast<std::size_t>(2 * B + 3 * num_chunks);
    ensure_host_meta(meta_elems);
    std::int32_t* mp = h_halo_meta_pinned_;
    std::memcpy(mp, h_seq_cstart.data(), B * sizeof(std::int32_t));
    std::memcpy(mp + B, h_seq_ccount.data(), B * sizeof(std::int32_t));
    std::memcpy(mp + 2 * B, h_c_seq.data(), num_chunks * sizeof(std::int32_t));
    std::memcpy(mp + 2 * B + num_chunks, h_c_Lm.data(), num_chunks * sizeof(std::int32_t));
    std::memcpy(mp + 2 * B + 2 * num_chunks, h_c_Rm.data(), num_chunks * sizeof(std::int32_t));

    std::int32_t* d_mp = nullptr;
    if (is_integrated_) {
      d_mp = d_halo_meta_mapped_;
    } else {
      DNATOK_CHECK_CUDA(cudaMemcpyAsync(
          ws_halo_meta_.data_ptr<std::int32_t>(), mp,
          meta_elems * sizeof(std::int32_t),
          cudaMemcpyHostToDevice, stream));
      d_mp = ws_halo_meta_.data_ptr<std::int32_t>();
    }

    std::int32_t* d_seq_cstart = d_mp;
    std::int32_t* d_seq_ccount = d_mp + B;
    std::int32_t* d_c_seq      = d_mp + 2 * B;
    std::int32_t* d_c_Lm       = d_mp + 2 * B + num_chunks;
    std::int32_t* d_c_Rm       = d_mp + 2 * B + 2 * num_chunks;

    // Phase 1: Dynamic warps_per_cta spreads small chunk grids across ALL SMs (48 to 160+ SMs)!
    const int max_halo_warps = use_wide_chunk ? 4 : 8;
    const int target_blocks  = std::max(1, num_sms_ * 3);
    const int warps_per_cta  = std::clamp((num_chunks + target_blocks - 1) / target_blocks, 1, max_halo_warps);
    const int num_blocks     = (num_chunks + warps_per_cta - 1) / warps_per_cta;
    const dim3 grid(num_blocks);
    const dim3 block(warps_per_cta * 32);

    auto launch_halo_phase1 = [&](auto ipt_tag, auto shift_tag) {
      constexpr int IPT       = decltype(ipt_tag)::value;
      constexpr int IPT_SHIFT = decltype(shift_tag)::value;
      constexpr int PAD_W     = 32 * (IPT + 1);
      if (use_compact_) {
        using SmT = WarpBpeSmem<std::uint16_t, std::uint16_t, true, true, PAD_W>;
        const int smem = warps_per_cta * static_cast<int>(sizeof(SmT));
        bpe_warp_unified_kernel<std::uint16_t, std::uint16_t, true, true, IPT, IPT_SHIFT>
            <<<grid, block, smem, stream>>>(
                d_compact_table_, d_wide_table_, table_shift32_, table_mask_,
                d_sym_bits_, d_rule_ab_, d_rule_ab32_,
                d_min_right_rule_, d_min_left_rule_, d_min_use16_,
                d_seed_code_, d_seed_lut64_,
                d_str_table_, str_shift_, str_mask_, d_str_pool_,
                vocab_.max_operand_len,
                d_bytes_ptr, d_offs_ptr, d_byte_to_id16_, has_barriers, num_chunks,
                d_c_seq, d_c_Lm, d_c_Rm,
                ws_chunk_sb_.data_ptr<std::int32_t>(),
                ws_chunk_eb_.data_ptr<std::int32_t>(),
                ws_chunk_toks_.data_ptr<std::int32_t>(),
                ws_chunk_counts_.data_ptr<std::int32_t>(),
                chunk_stride, nullptr, nullptr, 0, nullptr, false);
      } else {
        using SmT = WarpBpeSmem<std::int32_t, std::uint32_t, false, true, PAD_W>;
        const int smem = warps_per_cta * static_cast<int>(sizeof(SmT));
        bpe_warp_unified_kernel<std::int32_t, std::uint32_t, false, true, IPT, IPT_SHIFT>
            <<<grid, block, smem, stream>>>(
                d_compact_table_, d_wide_table_, table_shift64_, table_mask_,
                d_sym_bits_, d_rule_ab_, d_rule_ab32_,
                d_min_right32_, d_min_left32_, d_min_use32_,
                d_seed_code_, d_seed_lut64_,
                d_str_table_, str_shift_, str_mask_, d_str_pool_,
                vocab_.max_operand_len,
                d_bytes_ptr, d_offs_ptr, d_byte_to_id32_, has_barriers, num_chunks,
                d_c_seq, d_c_Lm, d_c_Rm,
                ws_chunk_sb_.data_ptr<std::int32_t>(),
                ws_chunk_eb_.data_ptr<std::int32_t>(),
                ws_chunk_toks_.data_ptr<std::int32_t>(),
                ws_chunk_counts_.data_ptr<std::int32_t>(),
                chunk_stride, nullptr, nullptr, 0, nullptr, false);
      }
    };

    if (use_wide_chunk) {
      launch_halo_phase1(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
    } else {
      launch_halo_phase1(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{});
    }

    // Fast 256-thread GPU seam stitch across all B sequences
    bpe_halo_stitch_fast_kernel<<<dim3(B), dim3(DNATOK_BLOCK_SIZE), 0, stream>>>(
        d_offs_ptr, d_seq_cstart, d_seq_ccount,
        ws_chunk_sb_.data_ptr<std::int32_t>(),
        ws_chunk_eb_.data_ptr<std::int32_t>(),
        ws_chunk_toks_.data_ptr<std::int32_t>(),
        ws_chunk_counts_.data_ptr<std::int32_t>(),
        chunk_stride,
        ws_out_tokens_.data_ptr<std::int32_t>(),
        ws_out_lengths_.data_ptr<std::int32_t>(),
        out_stride,
        d_gap_cnt,
        d_max_len,
        zero_tail);

    // Zero-Host-Sync Unconditional On-Device Phase-2 Re-Solver!
    ensure_global_workspace(B, std::max(1, T_max));
    const int ws_stride = static_cast<int>(ws_g_tk_.size(1));
    bpe_phase2_reconcile_device_kernel<<<dim3(B), dim3(DNATOK_BLOCK_SIZE), 0, stream>>>(
        d_gap_cnt,
        d_wide_table_, table_shift64_, table_mask_, d_sym_bits_,
        d_bytes_ptr, d_offs_ptr, d_byte_to_id32_, has_barriers,
        d_seq_cstart, d_seq_ccount,
        ws_chunk_sb_.data_ptr<std::int32_t>(),
        ws_chunk_eb_.data_ptr<std::int32_t>(),
        ws_chunk_toks_.data_ptr<std::int32_t>(),
        ws_chunk_counts_.data_ptr<std::int32_t>(),
        chunk_stride,
        ws_g_tk_.data_ptr<std::int32_t>(),
        ws_g_nx_.data_ptr<std::int32_t>(),
        ws_g_pv_.data_ptr<std::int32_t>(),
        reinterpret_cast<std::uint32_t*>(ws_g_rk_.data_ptr<std::int32_t>()),
        ws_g_nt_.data_ptr<std::int32_t>(),
        ws_g_fired_.data_ptr<std::uint8_t>(),
        ws_stride,
        ws_out_tokens_.data_ptr<std::int32_t>(),
        ws_out_lengths_.data_ptr<std::int32_t>(),
        out_stride,
        d_max_len,
        zero_tail);
  }

  void launch_sram_tier(const std::uint8_t* d_bytes_ptr,
                        const std::int64_t* d_offs_ptr,
                        int B, int T_max, bool has_barriers,
                        std::int32_t* d_out_toks,
                        std::int32_t* d_out_lens,
                        int out_stride,
                        std::int32_t* d_max_len,
                        bool zero_tail,
                        cudaStream_t stream) {
    dim3 grid(B);
    dim3 block(DNATOK_BLOCK_SIZE);
    if (T_max <= 512) {
      constexpr int smem = 11 * 512 + 256;
      bpe_sram_v2_kernel<2, 1><<<grid, block, smem, stream>>>(
          d_compact_table_, table_shift32_, table_mask_,
          d_min_use16_, d_seed_code_, d_seed_lut64_,
          d_bytes_ptr, d_offs_ptr, d_byte_to_id16_, has_barriers,
          d_out_toks, d_out_lens, out_stride, d_max_len, zero_tail);
    } else if (T_max <= 1024) {
      constexpr int smem = 11 * 1024 + 256;
      bpe_sram_v2_kernel<4, 2><<<grid, block, smem, stream>>>(
          d_compact_table_, table_shift32_, table_mask_,
          d_min_use16_, d_seed_code_, d_seed_lut64_,
          d_bytes_ptr, d_offs_ptr, d_byte_to_id16_, has_barriers,
          d_out_toks, d_out_lens, out_stride, d_max_len, zero_tail);
    } else if (T_max <= 2048) {
      constexpr int smem = 11 * 2048 + 256;
      bpe_sram_v2_kernel<8, 3><<<grid, block, smem, stream>>>(
          d_compact_table_, table_shift32_, table_mask_,
          d_min_use16_, d_seed_code_, d_seed_lut64_,
          d_bytes_ptr, d_offs_ptr, d_byte_to_id16_, has_barriers,
          d_out_toks, d_out_lens, out_stride, d_max_len, zero_tail);
    } else if (T_max <= 4096) {
      constexpr int smem = 11 * 4096 + 256;
      bpe_sram_v2_kernel<16, 4><<<grid, block, smem, stream>>>(
          d_compact_table_, table_shift32_, table_mask_,
          d_min_use16_, d_seed_code_, d_seed_lut64_,
          d_bytes_ptr, d_offs_ptr, d_byte_to_id16_, has_barriers,
          d_out_toks, d_out_lens, out_stride, d_max_len, zero_tail);
    } else {
      constexpr int smem = 11 * 8192 + 256;
      bpe_sram_v2_kernel<32, 5><<<grid, block, smem, stream>>>(
          d_compact_table_, table_shift32_, table_mask_,
          d_min_use16_, d_seed_code_, d_seed_lut64_,
          d_bytes_ptr, d_offs_ptr, d_byte_to_id16_, has_barriers,
          d_out_toks, d_out_lens, out_stride, d_max_len, zero_tail);
    }
  }

  void run_global_fallback(const std::uint8_t* d_bytes_ptr,
                           const std::int64_t* d_offs_ptr,
                           int B, int T_max, bool has_barriers,
                           std::int32_t* d_out_toks,
                           std::int32_t* d_out_lens,
                           int out_stride,
                           std::int32_t* d_max_len,
                           bool zero_tail,
                           cudaStream_t stream) {
    const int ws_T = std::max(1, T_max);
    ensure_global_workspace(B, ws_T);
    const int ws_stride = static_cast<int>(ws_g_tk_.size(1));
    bpe_global_v2_kernel<<<dim3(B), dim3(DNATOK_BLOCK_SIZE), 0, stream>>>(
        d_wide_table_, table_shift64_, table_mask_, d_sym_bits_,
        d_bytes_ptr, d_offs_ptr, d_byte_to_id32_, has_barriers,
        ws_g_tk_.data_ptr<std::int32_t>(),
        ws_g_nx_.data_ptr<std::int32_t>(),
        ws_g_pv_.data_ptr<std::int32_t>(),
        reinterpret_cast<std::uint32_t*>(ws_g_rk_.data_ptr<std::int32_t>()),
        ws_g_nt_.data_ptr<std::int32_t>(),
        ws_g_fired_.data_ptr<std::uint8_t>(),
        d_out_toks, d_out_lens, ws_stride, out_stride, d_max_len, zero_tail);
  }

  void ensure_scalar_workspace() {
    if (!ws_dev_scalars_.defined()) {
      ws_dev_scalars_ = torch::zeros(
          {16}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id_));
    }
  }

  void ensure_host_meta(std::size_t need_elems) {
    if (need_elems <= halo_meta_cap_ && h_halo_meta_pinned_ != nullptr) return;
    if (h_halo_meta_pinned_) {
      cudaFreeHost(h_halo_meta_pinned_);
      h_halo_meta_pinned_ = nullptr;
      d_halo_meta_mapped_ = nullptr;
    }
    std::size_t cap = std::max<std::size_t>(need_elems + 256, 4096);
    DNATOK_CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_halo_meta_pinned_),
                                    cap * sizeof(std::int32_t),
                                    cudaHostAllocMapped));
    DNATOK_CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_halo_meta_mapped_),
                                               h_halo_meta_pinned_, 0));
    halo_meta_cap_ = cap;
  }

  void ensure_discrete_input(std::int64_t total_bytes, int offs_elems) {
    auto u8_opts  = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_id_);
    auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_id_);
    const std::int64_t need_b = std::max<std::int64_t>(1, total_bytes);
    if (!ws_dev_bytes_.defined() || ws_dev_bytes_.size(0) < need_b) {
      ws_dev_bytes_ = torch::empty({need_b}, u8_opts);
    }
    if (!ws_dev_offs_.defined() || ws_dev_offs_.size(0) < offs_elems) {
      ws_dev_offs_ = torch::empty({offs_elems}, i64_opts);
    }
  }

  void ensure_output_workspace(int B, int T_cols) {
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id_);
    const std::int64_t need_elems = static_cast<std::int64_t>(B) * T_cols;
    bool realloc_out = !ws_out_tokens_.defined() ||
                       ws_out_tokens_.size(0) < B ||
                       ws_out_tokens_.size(1) < T_cols;
    if (!realloc_out && ws_out_tokens_.numel() > std::max<std::int64_t>(16LL << 20, need_elems * 16)) {
      realloc_out = true;
    }
    if (realloc_out) {
      const int Bh = ws_out_tokens_.defined() && ws_out_tokens_.numel() <= need_elems * 16
                         ? std::max(B, static_cast<int>(ws_out_tokens_.size(0)))
                         : B;
      const int Th = ws_out_tokens_.defined() && ws_out_tokens_.numel() <= need_elems * 16
                         ? std::max(T_cols, static_cast<int>(ws_out_tokens_.size(1)))
                         : T_cols;
      ws_out_tokens_ = torch::empty({Bh, Th}, i32_opts);
    }
    if (!ws_out_lengths_.defined() || ws_out_lengths_.size(0) < B) {
      ws_out_lengths_ = torch::empty({std::max(B, 64)}, i32_opts);
    }
  }

  void ensure_halo_workspace(int B, int num_chunks, int max_chunk_T) {
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id_);
    const int meta_need = 2 * B + 3 * num_chunks + 1;
    if (!is_integrated_ && (!ws_halo_meta_.defined() || ws_halo_meta_.size(0) < meta_need)) {
      ws_halo_meta_ = torch::empty({meta_need + 256}, i32_opts);
    }
    if (!ws_chunk_toks_.defined() ||
        ws_chunk_toks_.size(0) < num_chunks ||
        ws_chunk_toks_.size(1) < max_chunk_T) {
      const int Ch = std::max(num_chunks, ws_chunk_toks_.defined() ? static_cast<int>(ws_chunk_toks_.size(0)) : 0);
      const int Th = std::max(max_chunk_T, ws_chunk_toks_.defined() ? static_cast<int>(ws_chunk_toks_.size(1)) : 0);
      ws_chunk_sb_   = torch::empty({Ch, Th}, i32_opts);
      ws_chunk_eb_   = torch::empty({Ch, Th}, i32_opts);
      ws_chunk_toks_ = torch::empty({Ch, Th}, i32_opts);
    }
    if (!ws_chunk_counts_.defined() || ws_chunk_counts_.size(0) < num_chunks) {
      ws_chunk_counts_ = torch::empty({std::max(num_chunks, 128)}, i32_opts);
    }
  }

  void ensure_global_workspace(int B, int T_cols) {
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id_);
    auto u8_opts  = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_id_);
    if (!ws_g_tk_.defined() || ws_g_tk_.size(0) < B || ws_g_tk_.size(1) < T_cols) {
      ws_g_tk_    = torch::empty({B, T_cols}, i32_opts);
      ws_g_nx_    = torch::empty({B, T_cols}, i32_opts);
      ws_g_pv_    = torch::empty({B, T_cols}, i32_opts);
      ws_g_rk_    = torch::empty({B, T_cols}, i32_opts);
      ws_g_nt_    = torch::empty({B, T_cols}, i32_opts);
      ws_g_fired_ = torch::empty({B, T_cols}, u8_opts);
    }
  }

  int           device_id_            = 0;
  bool          is_integrated_        = false;
  int           num_sms_              = 1;
  int           max_optin_smem_       = 49152;
  bool          supports_sram_8192_   = false;
  bool          use_compact_          = true;
  int           num_merges_           = 0;
  std::int32_t  max_iters_            = 1024;
  bool          enable_halo_multi_sm_ = true;

  bool                  pipeline_configured_ = false;
  std::vector<NormOp>   norm_ops_;
  int                   pretok_mode_         = PRETOK_NONE;
  std::uint8_t          pretok_delim_        = 0;
  std::int64_t          pad_id_              = 0;
  torch::Tensor         remap_cuda_;

  VocabBuild    vocab_;

  std::int32_t*  d_byte_to_id32_   = nullptr;
  std::uint16_t* d_byte_to_id16_   = nullptr;
  std::uint32_t* d_sym_bits_       = nullptr;
  std::uint64_t* d_compact_table_  = nullptr;
  MergeSlot128*  d_wide_table_     = nullptr;
  std::uint32_t* d_rule_ab_        = nullptr;
  std::uint16_t* d_min_right_rule_ = nullptr;
  std::uint16_t* d_min_left_rule_  = nullptr;
  std::uint16_t* d_min_use16_      = nullptr;
  std::uint64_t* d_rule_ab32_      = nullptr;
  std::uint32_t* d_min_right32_    = nullptr;
  std::uint32_t* d_min_left32_     = nullptr;
  std::uint32_t* d_min_use32_      = nullptr;
  std::uint8_t*  d_seed_code_      = nullptr;
  std::uint64_t* d_seed_lut64_     = nullptr;
  SubstrSlot*    d_str_table_      = nullptr;
  std::uint8_t*  d_str_pool_       = nullptr;

  std::uint32_t  table_mask_       = 0;
  std::uint32_t  table_shift32_    = 0;
  std::uint32_t  table_shift64_    = 0;
  std::uint32_t  str_mask_         = 0;
  std::uint32_t  str_shift_        = 0;

  HostArenaSlot  ring_[4];
  std::uint64_t  ring_cursor_      = 0;
  std::vector<std::vector<std::uint8_t>> staged_rows_;

  std::int32_t*  h_halo_meta_pinned_ = nullptr;
  std::int32_t*  d_halo_meta_mapped_ = nullptr;
  std::size_t    halo_meta_cap_      = 0;

  torch::Tensor  ws_dev_scalars_;
  torch::Tensor  ws_dev_bytes_;
  torch::Tensor  ws_dev_offs_;
  torch::Tensor  ws_out_tokens_;
  torch::Tensor  ws_out_lengths_;

  torch::Tensor  ws_halo_meta_;
  torch::Tensor  ws_chunk_sb_;
  torch::Tensor  ws_chunk_eb_;
  torch::Tensor  ws_chunk_toks_;
  torch::Tensor  ws_chunk_counts_;

  torch::Tensor  ws_g_tk_;
  torch::Tensor  ws_g_nx_;
  torch::Tensor  ws_g_pv_;
  torch::Tensor  ws_g_rk_;
  torch::Tensor  ws_g_nt_;
  torch::Tensor  ws_g_fired_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "DNAtok GPU-native exact BPE (Warp-Cooperative Halo-Chunk BPE, Bit-7 In-Band Barriers, C++ PyUnicode_IS_ASCII Zero-Copy)";
  pybind11::class_<DNATokBPE>(m, "DNATokBPE")
      .def(pybind11::init<const std::string&, std::vector<std::int32_t>, std::int32_t>(),
           pybind11::arg("merges_path"),
           pybind11::arg("byte_to_id_lut"),
           pybind11::arg("max_iters") = 1024)
      .def("vocab_size", &DNATokBPE::vocab_size)
      .def("id_to_token", &DNATokBPE::id_to_token)
      .def("set_halo_multi_sm", &DNATokBPE::set_halo_multi_sm, pybind11::arg("enabled"))
      .def("configure_pipeline", &DNATokBPE::configure_pipeline,
           pybind11::arg("norm_spec"),
           pybind11::arg("pretok_mode"),
           pybind11::arg("pretok_delim_byte"),
           pybind11::arg("remap_cpu"),
           pybind11::arg("pad_id"))
      .def("encode_py_batch", &DNATokBPE::encode_py_batch,
           pybind11::arg("py_seqs"),
           pybind11::arg("left_pad") = false,
           pybind11::arg("fixed_max_cols") = 0)
      .def("tokenize_batch", &DNATokBPE::tokenize_batch,
           pybind11::arg("texts"),
           "Encode a batch of byte strings. Returns "
           "(ids[B,T_max] int32 cuda, lengths[B] int32 cuda).");
}
