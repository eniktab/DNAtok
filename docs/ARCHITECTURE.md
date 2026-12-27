# DNAtok Architecture (`v2.2.0`)

DNAtok wraps upstream Hugging Face (`PreTrainedTokenizerFast`, `PreTrainedTokenizer`) and byte-level (`Evo2ByteTokenizer`) genomic tokenizers behind a one-time structural/empirical discovery phase (`discover()`) and three GPU execution backends, with an optional CPU sliding-window BPE cache (`Cached LMM`) and exact upstream fallback.

## 1. Runtime Discovery & Verification (`discover()`)

During initialization (`dnatok.accelerate(tok)` or `DNATok.from_tokenizer(tok)`), `discover()` probes the upstream tokenizer without hardcoding model family names:
1. **Non-overlapping $k$-mer detection ($k \in \{2,\ldots,6\}$):** Probes single nucleotides, canonical $k$-mers over `\{A,C,G,T,N\}`, partial-$k$ tails ($1 \le r < k$), constant prefix/suffix boundary tokens (such as `<cls>...<eos>` or `<dna>...</dna>`), and frame-shifting `N` probes (`"N" + km1`, `"AAN" + km2`), building a $5^k$ `int64` lookup table plus $\sum_{r=1}^{k-1} 5^r$ partial-tail tables (`15.6 KB` for $k=6$) and verifying 32 sequences spanning partial tails and `N`-shifts against the upstream tokenizer.
2. **Single-nucleotide / byte LUT detection:** Probes all 128 ASCII code points at sequence-initial and continuation positions (`ascii_start_lut` and `ascii_lut`, 256 `int64` entries each), records any byte whose presence triggers multi-character special tokens (e.g., `<+>` in gLM2), and checks 4-sequence batch parity.
3. **Subword BPE compilation:** Parses `tokenizer.json`, compiles normalizers (`Strip`, `Lowercase`, `Uppercase`, `Prepend`, literal `Replace`, `N{k,}` run collapse, and multiline `^` insertion) and pre-tokenizers (`Whitespace`, `WhitespaceSplit`, `Split`) into C++17 staging metadata, builds the ranked merge lookup table, and enforces a 16-sequence post-compile parity gate before enabling `CUDA_BPE`.

## 2. Backend 1: Vectorized Single-Nucleotide & Layer-0 Lookup (`dnatok_fast_lut.cu`)

- **C++17 zero-copy staging:** Inspects `PyUnicode_DATA(s)` directly across OpenMP host threads (`PyUnicode_IS_ASCII`), staging bytes into a persistent double-buffered pinned host slab (`cudaHostAllocMapped`) while checking the 256-byte fallback-trigger mask in the same pass.
- **GPU lookup & optional Layer-0 fusion (`tokenize_and_embed`):** Maps staged `uint8` bytes through the 256-entry `int64` LUT via 16-byte `uint4` loads, or fuses byte lookup with `W_emb` embedding gather directly into `[B, L, D]` (caching `W_emb` in shared memory whenever `V * D * sizeof(dtype) <= 32 KB` with 16-byte row alignment and emitting 128-bit PTX `st.global.cs.v4.u32` streaming stores).

## 3. Backend 2: Single-Pass Fixed-Frame & Frame-Shifting $k$-mer Kernel (`dnatok_fast_lut.cu`)

- **Fixed-frame $k$-mers (GENERator-v2, Carbon) & pure-`ACGT` batches:** Host C++17 staging tracks whether any `N` or non-`ACGT` byte appears in the batch (`!has_n`) at zero extra pass cost. Pure-`ACGT` batches and fixed-frame tokenizers pack base-5 indices directly in registers and resolve partial-$k$ tails from the $5^r$ tail table in a single pass.
- **Frame-shifting `[ACGT]{6}|N` $k$-mers (NTv2, SegmentNT):** When a batch contains `N`, a tiled 256-thread `cub::BlockScan` kernel computes exact prefix segment offsets and output positions (in shared memory for $L \le 4{,}096$ bp and device workspace for $L > 4{,}096$ bp) without host-CPU tokenization fallback.

## 4. Backend 3: Dynamic Causal-Horizon Wavefront & Overlapping-Window CUDA BPE (`dnatok_bpe.cu`)

- **Merge hash table:** Open-addressed power-of-two table of $\max(64, 2^{\lceil \log_2(2R + 16) \rceil})$ slots ($\le 50\%$ load factor), using 8-byte Fibonacci-hashed compact slots when $V \le 65{,}534$ and $R \le 65{,}534$ alongside 16-byte MurmurHash3-mixed wide slots for larger vocabularies and Phase-2 boundary reconciliation.
- **In-band bit-7 split barriers:** C++17 staging packs pre-tokenization split boundaries directly into bit 7 of the last ASCII byte of each piece, preventing cross-delimiter merges without offset arrays.
- **Dynamic causal-horizon wavefront merging:** Initializes Wave 0 from a `2.25 KB` `16 x 16` shared-memory nucleotide dimer LUT, tracks global minimum active rank $r_{\min}$ and causal horizon $H_{\mathrm{dyn}}$ (Theorem 1), merges all mutually safe pairs below $H_{\lim} = \min(H_{\mathrm{dyn}}, 2r_{\min} + 64)$ per wave, and collapses arbitrary-length homopolymers in $O(\log L)$ steps via a 3-bit boolean monoid scan.
- **Multi-tier SM dispatch:** Compact sequences up to $L \le 4{,}160$ bp ($8{,}192$ bp when $L_{\max} > 32$ and $B \ge 2$) run in zero-halo shared-memory blocks; high-batch short reads or wide vocabularies run one warp per sequence; and long contigs ($8{,}192$–$32{,}768+$ bp) partition across all streaming multiprocessors into adaptive 256/512-byte overlapping warp windows ($W=192$–$448, H=32$ or $W=128$–$384, H=64$), rolling back halo-touching tokens and reconciling uncovered boundary gaps on-device. Micro-calls of $B \le 2$ and $\le 1{,}024$ total bp short-circuit on the host unless `DNATOK_FORCE_GPU_BPE=1` is set.

## 5. Opt-In CPU Sliding-Window Cache (`Cached LMM`, `dnatok_lmm_bpe.py`)

Disabled by default (`enable_lmm_cache=False`) and placed behind `CUDA_BPE` on GPU devices (unless `prefer_lmm_cache=True`), `CachedLMMBPE` memoizes $K$-bp windows ($K = 2L_{\max} + 2$, safety margin $\sigma = L_{\max}$) for CPU-only repeated-cohort streaming on non-SentencePiece BPE tokenizers.
