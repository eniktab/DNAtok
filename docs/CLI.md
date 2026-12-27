# `dnatok` Command-Line Reference (`v2.2.0`)

Installing `dnatok` registers the `dnatok` CLI entry point. Every subcommand supports `--json` for machine-readable output.

## Subcommands

| Command | Description |
| :--- | :--- |
| `dnatok --version` (`-V`) | Print installed `dnatok` version (`dnatok 2.2.0`). |
| `dnatok doctor [--json]` | Zero-network diagnostic checking Python, PyTorch, GPU compute capability, AOT/JIT CUDA extensions, and synthetic parity. |
| `dnatok list-models [--json]` | List all 19 validated open-weight configurations across 16 genomic model families (`H200/A100/GB10`). |
| `dnatok info --model <ID> [--json]` | Probe `<ID>` and report discovered backend (`ASCII_LUT`, `KMER_LUT(k=6)`, `CUDA_BPE`, `CachedLMMBPE(opt-in)`, or `upstream-reference`). |
| `dnatok encode --model <ID> --seq <DNA> [--json]` | Encode a DNA sequence on GPU (or CPU) and print token IDs. |
| `dnatok certify --model <ID> [--n 128] [--window 1024] [--out cert.json]` | Issue a SHA-256-bound structural and empirical parity certificate (exit 0 iff `verified_exact == true`). |
| `dnatok validate --model <ID> [--n 1000] [--window 1024]` | Compare `n` random DNA sequences against the upstream tokenizer (exit 0 iff `0` mismatches). |
| `dnatok bench --model <ID> [--n 1024] [--window 1024] [--chunk 64] [--hf-threads 8]` | Run a symmetric device-ready throughput benchmark comparing `DNAtok` against multi-threaded Hugging Face. |
| `dnatok demo --model <ID>` | Run `info` + `encode` + `certify` + `bench` end-to-end. |

## Environment Variables

| Variable | Effect |
| :--- | :--- |
| `DNATOK_BUILD_CUDA=1` | Compile `dnatok_bpe_v2` and `dnatok_fast_lut_v3` AOT CUDA extensions during `pip install --no-build-isolation .`. |
| `DNATOK_FORCE_GPU_BPE=1` | Force GPU BPE kernel execution even on micro-batches ($B \le 2$, total $\le 1{,}024$ bp). |
| `DNATOK_LMM_ENABLE=1` | Enable opt-in CPU `CachedLMMBPE` fallback when `enable_lmm_cache` is not explicitly set. |
| `DNATOK_LMM_CACHE_PATH` | Path to a pre-warmed `CachedLMMBPE` binary cache file. |
| `DNATOK_MODEL_CACHE_DIR` | Optional shared offline Hugging Face model cache root on air-gapped HPC clusters. |
| `DNATOK_DATA_DIR` | Optional directory for downloaded FASTA/VCF/BED files in `bio_examples/`. |
| `DNATOK_QUIET_CUDA_WARN=1` | Silence the one-time `RuntimeWarning` emitted if a CUDA GPU is present without `nvcc`. |
| `DNATOK_LOG_LEVEL` | Logging verbosity (`WARNING` default, `INFO`, `DEBUG`). |
