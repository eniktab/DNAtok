# Building, Verifying, and Deploying DNAtok Containers

This guide covers reproducible builds and verification for both Docker (`docker/Dockerfile` and `docker/Dockerfile.ngc`) and HPC Apptainer/Singularity (`docker/dnatok.def`).

## 1. Local Docker Build & Two-Tier Smoke Test

```bash
# Build default GHCR image
docker build -f docker/Dockerfile -t dnatok:v2.2.0 .

# Tier 1: Zero-network offline verification (runs in ~5 s; verifies AOT CUDA fatbins + synthetic parity)
docker run --rm --gpus all --network none dnatok:v2.2.0 /work/docker/smoke_test.sh --offline

# Tier 2: Full 10-model certification + pytest suite with cached Hugging Face snapshots
docker run --rm --gpus all -v "$HOME/.cache/huggingface:/work/.hf-cache" \
    dnatok:v2.2.0 /work/docker/smoke_test.sh
docker run --rm --gpus all -v "$HOME/.cache/huggingface:/work/.hf-cache" \
    dnatok:v2.2.0 pytest -q
```

## 2. Full Manuscript Benchmark Reproduction (`Dockerfile.ngc`)

To reproduce all paper benchmarks across Ampere (`sm_80`), Hopper (`sm_90`), and Grace Blackwell (`sm_121`)—including `Evo 2` (`vortex`)—build `docker/Dockerfile.ngc`:

```bash
docker build -f docker/Dockerfile.ngc -t dnatok:v2.2.0-ngc .
docker run --rm --gpus all \
    -v "$HOME/.cache/huggingface:/work/.hf-cache" \
    -v "$(pwd)/results:/work/results" \
    dnatok:v2.2.0-ngc \
    python3 benchmarks/verify_cross_arch_bit_identity.py --out /work/results/bit_identity.json
```

## 3. HPC Cluster Deployment (Apptainer / Singularity)

On Slurm or PBS Pro clusters where compute nodes lack outbound internet access:

```bash
# 1. On a build workstation or login node with internet access:
apptainer pull dnatok.sif docker://ghcr.io/eniktab/dnatok:v2.2.0
# (or from the full NGC definition: apptainer build dnatok_ngc.sif docker/dnatok.def)

# 2. On an allocated GPU compute node:
apptainer exec --nv \
    -B /path/to/shared/hf-cache:/work/.hf-cache \
    --env HF_HUB_OFFLINE=1 \
    dnatok.sif dnatok doctor
```
