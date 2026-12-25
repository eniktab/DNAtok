# DNAtok v2 Biological Case Studies & Production Benchmarks

Five end-to-end genomic pipelines evaluating **DNAtok v2** (`DNATok.from_tokenizer(tok)` + `encode_batch_to_device(batch, device="cuda")`) on real public reference sequences (`GRCh38`), `ClinVar` variants, and `ENCODE` ChIP-seq coordinates across all three genomic foundation model tokenization regimes.

**Design invariants:**
- **100% bit-exactness & logit parity:** Every script verifies `0` token-ID and `attention_mask` mismatches against upstream tokenizers (`>= 1,000` sequences per run) and verifies downstream `torch.allclose` model output parity.
- **Symmetric 100%-dataset accounting:** Both baselines and `DNAtok v2` process the exact same sequences and retain full output shards without scratch-buffer overwrite shortcuts or partial-shard extrapolation.
- **Isolated Rayon thread pools:** Multi-threaded Hugging Face Rust comparisons (`hf_t1`, `hf_t8`, `hf_t16`) execute in isolated subprocesses so one-time Rayon pool initialization never leaks across runs.
- **Production baselines included:** Pipeline 04 benchmarks synchronous (`num_workers=0`), producer-consumer pipelined, and spawned multi-worker `PyTorch DataLoader(num_workers=4, pin_memory=True)` execution alongside in-process 20 Hz NVML GPU power/energy (`J/Mbp`) telemetry.

| Pipeline | Representative Models | Tokenization Regime | Public Dataset |
| :--- | :--- | :--- | :--- |
| `01_evo2_clinvar_variants` | Evo 2 (1B / 7B, Arc Institute, *Nature* 2026) | Single-nucleotide (`vortex` byte-level) | ClinVar chr17 pathogenic & benign SNVs (paired 4 kbp ref/alt windows) |
| `02_ntv3_chr21_regulatory` | NTv3-8M / 100M / 650M (InstaDeep, 2025) | Single-nucleotide (`PreTrainedTokenizer`) | GRCh38 chr21 chromosome tiling |
| `03_dnabert2_encode_ctcf` | DNABERT-2 (117M pretrained MosaicBERT ALiBi) | Subword BPE (`4,096` vocab, `CUDA_BPE_v2`) | ENCODE GM12878 CTCF ChIP-seq peaks + matched controls |
| `04_sustained_throughput` | All 16 SOTA GFM families (2023–2026) | 1-nt, fixed-stride $k=6$, subword BPE | Sustained sequential, pipelined, & `DataLoader(num_workers=4)` inference + NVML energy |
| `05_pretokenize_phase` | All 16 SOTA GFM families (2023–2026) | 1-nt, fixed-stride $k=6$, subword BPE | Full-dataset shard materialization across GRCh38 chr21 |

## Supported Hardware & Container Runtime

`DNAtok v2` runs inside the official NGC PyTorch 25.11 container (`docker/Dockerfile` and `docker/dnatok.def`, repository `https://github.com/eniktab/DNAtok`) across NVIDIA Ampere (`A100`, `sm_80`), Hopper (`H100`/`H200`, `sm_90`), and Grace Blackwell (`GB10`/`B200`, `sm_100`/`sm_120`/`sm_121`). `dnatok_bpe.cu` compiles directly against standard CUDA Toolkit `<cub/cub.cuh>` headers with zero external `cuCollections` build dependency.
