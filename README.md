# DNAtok: Eliminating Host-Side Tokenization Bottlenecks in Genomic Foundation Models

[![Tests & Wheel CI](https://github.com/eniktab/DNAtok/actions/workflows/tests.yml/badge.svg)](https://github.com/eniktab/DNAtok/actions/workflows/tests.yml)
[![Container GHCR](https://github.com/eniktab/DNAtok/actions/workflows/docker-build.yml/badge.svg)](https://github.com/eniktab/DNAtok/pkgs/container/dnatok)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eniktab/DNAtok/blob/main/examples/dnatok_colab_quickstart.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2601.05531-b31b1b.svg)](https://arxiv.org/abs/2601.05531)

**DNAtok** (`dnatok`) is an open-source GPU tokenization runtime that wraps standard Hugging Face genomic tokenizers (`PreTrainedTokenizerFast`, `PreTrainedTokenizer`, and byte-level `Evo 2`) without modifying model checkpoints or call sites. During initialization, DNAtok probes the upstream tokenizer, verifies candidate outputs against reference encodings, and dispatches runtime batches through C++17 zero-copy staging into one of three GPU backends—a 256-entry vectorized ASCII lookup table (1-nt), a single-pass fused $5^k$ lookup kernel (fixed-frame and frame-shifting 6-mer), or a dynamic causal-horizon overlapping-window CUDA byte-pair encoding (BPE) kernel—with an optional CPU sliding-window lookahead-margin cache (`Cached LMM`) and exact fallback to the upstream tokenizer on unsupported inputs.

Validated across **19 open-weight configurations spanning 16 genomic foundation-model families** on **NVIDIA Grace Blackwell GB10** (`sm_121`), **Hopper H200** (`sm_90`), and **Ampere A100** (`sm_80`) ($n = 5$ counterbalanced replicates per GPU; `0` mismatches across all `399/399` cross-architecture verification tests, `73,302` sequence evaluations, and `37,487,886` tokens):

- **Sustained End-to-End Inference (18 pretrained models):** Accelerates Nucleotide Transformer v3-8M inference by `3.35x` on GB10 (raising mean sampled GPU utilization from `26.6%` to `96.0%` and cutting sampled GPU energy from `70.1` to `39.3 J/Mbp`) and `29.95x` on H200 (`2.6%` to `98.6%`) and A100, matching or outperforming 4-worker PyTorch `DataLoader` prefetching (up to `1.23x` faster without worker-spawn memory duplication).
- **Subword BPE (8 configurations):** Reaches `161.8–497.5 Mbp/s` in offline pre-tokenization on GB10 (`18.4–66.5x` over the fastest 1–16-thread Hugging Face Rust BPE baseline on GB10, `28.8–64.0x` on H200, and `19.8–65.1x` on A100), peaking at `735.8 Mbp/s` (`102.3x`) on batched 1,024-bp `DNABERT-2` streams on GB10 (`827.8 Mbp/s` on H200) and sustaining `68.9 Mbp/s` (`18.1x` vs. 8-thread Rust) on single 32,768-bp contigs.
- **Non-Overlapping 6-mer (5 configurations) & Single-Nucleotide / Mixed-Modality (6 configurations):** Reaches `530.7–2,302.7 Mbp/s` across Hugging Face lookup vocabularies on GB10 (`66.1–1,009x` over 1–16-thread Hugging Face; up to `2,194x` on A100) and `5,151.1 Mbp/s` (`26.9x`) on `Evo 2` byte streams.

---

## Installation

```bash
# Install directly via pip (includes core Hugging Face & JIT build dependencies):
pip install git+https://github.com/eniktab/DNAtok.git

# Or clone for local development & ahead-of-time (AOT) CUDA fatbin compilation:
git clone https://github.com/eniktab/DNAtok.git
cd DNAtok
DNATOK_BUILD_CUDA=1 pip install --no-build-isolation -e ".[dev,examples]"

# Verify GPU, CUDA kernels, and zero-network parity in <2 seconds:
dnatok --version
dnatok doctor
```

> **Note for CUDA GPU users:** Ahead-of-time wheels (`DNATOK_BUILD_CUDA=1`) and our prebuilt container (`ghcr.io/eniktab/dnatok:latest`) require **no** runtime compiler. Plain source installs compile `dnatok_bpe.cu` and `dnatok_fast_lut.cu` automatically on first GPU call via `nvcc` and fall back cleanly (with an explicit `RuntimeWarning`) if no CUDA toolkit is installed.

---

## Quickstart (One-Line Hugging Face Drop-In)

```python
import dnatok
from transformers import AutoTokenizer

# 1. One-line drop-in wrapper (zero downstream call-site changes)
tok = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
tok = dnatok.accelerate(tok, device="cuda")

batch = tok(["ACGTACGTNNTGCA", "GATTACA" * 128], return_tensors="pt", padding=True)
# -> batch["input_ids"], batch["attention_mask"] materialized directly on cuda:0

# 2. Issue a SHA-256 structural + empirical parity certificate
cert = dnatok.certify(tok)
assert cert.verified_exact

# 3. Dual-stream async GPU prefetching + mmap FASTA / VCF streaming
from dnatok.io import FastaWindowStream, VcfRefAltStream

dna = dnatok.from_tokenizer(tok)
for ids_gpu, mask_gpu in dna.prefetch_batches(["ACGT" * 1024] * 1024, batch_size=64, device="cuda"):
    pass  # overlaps C++17 staging + GPU tokenization behind model(ids_gpu, attention_mask=mask_gpu)
```

---

## Prebuilt Container (Docker & Apptainer)

```bash
# Pull public image from GitHub Container Registry:
docker pull ghcr.io/eniktab/dnatok:latest
docker run --rm --gpus all ghcr.io/eniktab/dnatok:latest dnatok doctor

# Run end-to-end demo with persistent Hugging Face cache:
mkdir -p .hf-cache
docker run --rm --gpus all -v "$(pwd)/.hf-cache:/work/.hf-cache" \
    ghcr.io/eniktab/dnatok:latest \
    dnatok demo --model InstaDeepAI/NTv3_650M_post_131kb

# Convert to rootless Apptainer .sif on Slurm / PBS Pro HPC clusters:
apptainer pull dnatok.sif docker://ghcr.io/eniktab/dnatok:v2.2.0
apptainer exec --nv dnatok.sif /work/docker/smoke_test.sh --offline
```

See [`docker/README.md`](docker/README.md), [`docs/CLI.md`](docs/CLI.md), and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full CLI, architecture, and NGC CUDA 13.0 (`docker/Dockerfile.ngc`) benchmark reproduction instructions.

---

## Validated Genomic Foundation Models (19 Configurations, 16 Families)

- **Subword BPE (8):** `DNABERT-2 (117M)`, `DNABERT-S (117M)`, `GROVER (86M)`, `GENA-LM-T2T (111M)`, `GenomeOcean (100M)`, `Mistral-DNA (138M)`, `Omni-DNA (116M)`, `METAGENE-1 (7B)`
- **Non-Overlapping 6-mer (5):** `NTv2 (50M)`, `NTv2 (500M)`, `SegmentNT (559M)`, `GENERator-v2 (1.2B)`, `Carbon (500M)`
- **Single-Nucleotide / 1-nt & Mixed-Modality (6):** `NTv3 (8M/100M/650M)`, `HyenaDNA (1k-1M)`, `Caduceus-PS (131k)`, `PlantCaduceus (L20)`, `gLM2 (650M)`, `Evo 2 (1B/7B)`

Run `dnatok list-models` for Hugging Face repository IDs, discovered backends, and vocabulary notes, or see [`bio_examples/`](bio_examples/README.md) for ClinVar `BRCA1`, chromosome 21 regulatory tiling, and ENCODE GM12878 CTCF biological workflows.

---

## Citation

If you use DNAtok in your work, please cite (or use GitHub's **Cite this repository** button):

```bibtex
@article{niktab2026dnatok,
  title   = {{DNAtok}: eliminating host-side tokenization bottlenecks in genomic foundation models},
  author  = {Niktab, Eli and Patel, Hardip},
  journal = {arXiv preprint arXiv:2601.05531},
  year    = {2026},
  doi     = {10.48550/arXiv.2601.05531},
  url     = {https://github.com/eniktab/DNAtok},
  note    = {Submitted to Genome Biology}
}
```

## License

Apache License 2.0 (`Copyright 2024-2026 Eli Niktab and Hardip Patel`). See [`LICENSE`](LICENSE).
