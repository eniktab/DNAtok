# DNAtok Container Images (Docker & Apptainer)

Prebuilt, self-contained CUDA container images covering all 19 validated open-weight configurations across 16 genomic foundation-model families, with ahead-of-time (AOT) compiled CUDA fatbins (`dnatok_bpe_v2` and `dnatok_fast_lut_v3`) for `<1 ms` startup and zero runtime `nvcc` requirement.

## 1. Pull Public Image from GitHub Container Registry (GHCR)

```bash
docker pull ghcr.io/eniktab/dnatok:latest

# Zero-network GPU & kernel health check:
docker run --rm --gpus all ghcr.io/eniktab/dnatok:latest dnatok doctor

# Interactive demo with persistent host Hugging Face cache:
mkdir -p .hf-cache
docker run --rm --gpus all -v "$(pwd)/.hf-cache:/work/.hf-cache" \
    ghcr.io/eniktab/dnatok:latest \
    dnatok demo --model zhihan1996/DNABERT-2-117M
```

## 2. Two Container Targets

| File | Base Image | Target GPUs | Purpose |
| :--- | :--- | :--- | :--- |
| `docker/Dockerfile` | `pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel` | `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90+PTX` | Compact (~5 GB), license-clean default image published to `ghcr.io/eniktab/dnatok:latest` / `:v2.2.0`. |
| `docker/Dockerfile.ngc` | `nvcr.io/nvidia/pytorch:25.11-py3` (CUDA 13.0) | `sm_80`–`sm_121+PTX` (incl. Grace Blackwell GB10 & Hopper H200) | Exact manuscript benchmark reproduction environment including `evo2` / `vortex`. |
| `docker/dnatok.def` | `nvcr.io/nvidia/pytorch:25.11-py3` | `sm_80`–`sm_121+PTX` | Rootless HPC Singularity / Apptainer `.sif` recipe for Slurm and PBS Pro clusters. |

## 3. Build Locally

```bash
# Compact redistributable image:
docker build -f docker/Dockerfile -t dnatok:v2.2.0 .

# Full NGC CUDA 13.0 + Blackwell + Evo 2 benchmark image:
docker build -f docker/Dockerfile.ngc -t dnatok:v2.2.0-ngc .
```

## 4. Air-Gapped HPC Verification & Apptainer Usage

```bash
# Convert GHCR image directly to an Apptainer .sif on an HPC login/build node:
apptainer pull dnatok_v2.2.0.sif docker://ghcr.io/eniktab/dnatok:v2.2.0

# Run offline smoke test on an air-gapped GPU compute node (zero internet required):
apptainer exec --nv dnatok_v2.2.0.sif /work/docker/smoke_test.sh --offline

# Run biological case studies with pre-cached Hugging Face models and genomic data:
apptainer exec --nv \
    -B /path/to/shared/hf-cache:/work/.hf-cache \
    -B /path/to/genomic_data:/data \
    --env DNATOK_DATA_DIR=/data \
    dnatok_v2.2.0.sif \
    python3 /work/bio_examples/03_dnabert2_encode_ctcf/run.py --out-dir /tmp/ctcf_out
```
