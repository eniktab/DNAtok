# DNAtok: GPU-Native Tokenization for Genomic Foundation Models

**DNAtok** wraps upstream Hugging Face and byte-level (`vortex`) genomic foundation-model tokenizers in an exact runtime discovery and GPU dispatch layer, delivering `(input_ids, attention_mask)` directly on CUDA devices without modifying model checkpoints.

## Highlights

- **Zero-Dependency CUDA C++17 Build:** `src/dnatok_bpe_kernel/dnatok_bpe.cu` and `src/dnatok_bpe_kernel/dnatok_fast_lut.cu` compile directly against standard CUDA Toolkit `<cub/cub.cuh>` headers (`sm_80` Ampere A100, `sm_90` Hopper H200, and `sm_100`/`sm_120`/`sm_121` Grace Blackwell GB10).
- **100.0% Cross-Architecture Token & Mask Bit-Identity:** Verified across **19 open-weight configurations spanning 16 genomic foundation-model families (2023-2026)** and **7 operational settings** on **NVIDIA GB10 (`sm_121`), H200 (`sm_90`), and A100 (`sm_80`)** with **0 mismatches** across **399/399** setting cells (**73,302** sequence evaluations, **37,487,886** verified tokens, identical cross-GPU SHA-256 digests), **79** automated `pytest` checks (`112` parametrized items), and **6** Cached LMM persistence suites.
- **High-Throughput GPU Backends ($n = 5$ replicates across GB10, H200, and A100):**
  - **Subword BPE (8 models):** `161.8-497.5 Mbp/s` in offline pre-tokenization on GB10 (**`18.38-66.5x`** over 1-16-thread Hugging Face Rust BPE on GB10, **`28.8-64.0x`** on H200, and **`19.8-65.1x`** on A100, peaking at **`735.8 Mbp/s` / `102.3x`** on batched 1,024-bp `DNABERT-2` streams on 48-SM GB10 and scaling linearly from 150-bp reads to 32.8-kbp contigs via C++17 `PyUnicode_IS_ASCII` zero-copy staging, in-band bit-7 pre-tokenization barriers, dynamic causal-horizon multi-rank wavefront merging, and adaptive overlapping warp windows).
  - **Non-Overlapping $k$-mer (5 models, $k=6$):** `737.6-942.0 Mbp/s` on GB10 (**`66.1-295.9x`** over upstream tokenizers via a single-pass fused CUDA kernel supporting both fixed-frame `<dna>...</dna>` models and frame-shifting `[ACGT]{6}|N` parallel $O(\log L)$ scans).
  - **Single-Nucleotide & Mixed-Modality (6 models):** `530.7-2302.7 Mbp/s` on GB10 (**`171.8-1009x`** over Hugging Face wrappers, plus `145.1 Mbp/s` fused Layer-0 `tokenize_and_embed` with shared-memory caching and PTX cache-streaming stores).
  - **Sustained Inference & Co-Optimization (18 pretrained checkpoints):** Dual-stream `prefetch_batches()` overlaps tokenization behind GPU compute in-process without worker-spawn memory duplication, reaching **`3.35x`** on `NTv3-8M` on GB10 (**`30.0x`** on H200 and **`29.9x`** on A100) and **`1.37x`** on `DNABERT-2-117M` when paired with opt-in `optimize_model=True` (`torch.nn.attention.flex_attention` register ALiBi).

## Quickstart (1-Line Drop-In & Streaming APIs)

```python
import dnatok
from transformers import AutoTokenizer

# 1. Zero-call-site-change 1-line Hugging Face drop-in (`BatchEncoding` on GPU)
tok = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
tok = dnatok.accelerate(tok, device="cuda")
batch = tok(["ACGT" * 256, "TGCA" * 256], return_tensors="pt", padding=True)

# 2. Issue a SHA-256 structural & empirical parity certificate
cert = dnatok.certify(tok)
print(cert.proof_tier, cert.verified_exact, cert.upstream_sha256[:16])

# 3. Dual-stream overlapped prefetching & zero-copy mmap FASTA / VCF streaming
dna = dnatok.from_tokenizer(tok)
for ids_gpu, mask_gpu in dna.prefetch_batches(sequences, batch_size=64, device="cuda"):
    outputs = model(input_ids=ids_gpu, attention_mask=mask_gpu)

# 4. Stream indexed .fa/.fai intervals or centered Ref/Alt VCF variant windows directly to GPU
fasta_stream = dnatok.FastaWindowStream("chr21.fa", [("chr21", 14_000_000, 14_004_096, "+")], batch_size=64)
for ids_gpu, mask_gpu in fasta_stream.iter_device_batches(tok, device="cuda"):
    outputs = model(input_ids=ids_gpu, attention_mask=mask_gpu)
```

## Installation & Containers

### Python Package (`pip` / `uv`)

```bash
# Install with CPU + JIT CUDA extension support (auto-compiles CUDA kernels when nvcc is present)
pip install -e .

# Optional: force Ahead-of-Time (AOT) compilation of CUDA C++17 extensions during wheel build
DNATOK_BUILD_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;9.0;12.0;12.1+PTX" pip install --no-build-isolation .
```

### Verified Docker & Rootless Apptainer / Singularity

```bash
# Build multi-arch GPU container (AOT-compiled CUDA extensions, rootless --user compatible)
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile -t dnatok:v2.1 .

# Run full 79-test GPU pytest suite + rootless 10-family parity certification smoke test
docker run --rm --gpus all --user $(id -u):$(id -g) dnatok:v2.1 dnatok list-models
docker run --rm --gpus all --user $(id -u):$(id -g) dnatok:v2.1 bash /work/docker/smoke_test.sh

# Build Apptainer SIF for shared HPC clusters (Slurm / PBS Pro)
apptainer build dnatok_v2.1.sif docker/dnatok.def
```

## Command-Line Interface & Parity Certification

```bash
dnatok list-models
dnatok info     --model zhihan1996/DNABERT-2-117M
dnatok certify  --model zhihan1996/DNABERT-2-117M --n 256 --window 1024 --out dnabert2_cert.json
dnatok validate --model InstaDeepAI/nucleotide-transformer-v2-50m-multi-species --n 1000
dnatok bench    --model InstaDeepAI/NTv3_650M_post_131kb --window 4096 --n 1024 --hf-threads 8
```

## Validated Model Families (19 Configurations Across 16 Families)

| Tokenization Scheme | Validated Configurations | Active GPU Backend |
| :--- | :--- | :--- |
| **Subword BPE (8)** | `DNABERT-2-117M`, `DNABERT-S`, `GROVER`, `GENA-LM-BERT-T2T`, `GenomeOcean-100M`, `Mistral-DNA-138M`, `Omni-DNA-116M`, `METAGENE-1-7B` | `CUDA_BPE` (`dnatok_bpe.cu`) |
| **Non-Overlapping $k=6$ (5)** | `NTv2-50M`, `NTv2-500M`, `SegmentNT-559M`, `GENERator-v2-1.2B`, `Carbon-500M` | `KMER_LUT` (`dnatok_fast_lut.cu`) |
| **1-nt & Mixed-Modality (6)** | `NTv3-8M/100M/650M`, `HyenaDNA-1M`, `Caduceus-PS-131k`, `PlantCaduceus-L20`, `gLM2-650M`, `Evo 2-1B/7B` | `ASCII_LUT` + Layer-0 `tokenize_and_embed` |

## Citation

```bibtex
@article{niktab2026dnatok,
  title   = {{DNAtok}: Eliminating Host-Side Tokenization Bottlenecks in Genomic Foundation Models},
  author  = {Niktab, Eli and Patel, Hardip},
  journal = {Genome Biology},
  year    = {2026}
}
```

## License

Apache License 2.0.
