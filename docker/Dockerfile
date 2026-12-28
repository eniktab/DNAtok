# DNAtok — Public redistributable CUDA container (`ghcr.io/eniktab/dnatok`).
#
# Base: Official PyTorch CUDA 12.6 devel image (BSD/Apache redistributable, ~5 GB).
# Ahead-of-time compiles `dnatok_bpe_v2` and `dnatok_fast_lut_v3` across Turing,
# Ampere, Ada, and Hopper (`sm_75;80;86;89;90+PTX`) for <1 ms zero-JIT startup.
# For full CUDA 13.0 / Grace Blackwell (`sm_121`) + Evo 2 (`vortex`) benchmark
# reproduction, see `docker/Dockerfile.ngc` and `docker/dnatok.def`.

ARG BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="DNAtok"
LABEL org.opencontainers.image.version="2.2.0"
LABEL org.opencontainers.image.description="Eliminating host-side tokenization bottlenecks across 16 genomic foundation-model families."
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.source="https://github.com/eniktab/DNAtok"

WORKDIR /work

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV HF_HOME=/work/.hf-cache
ENV HF_MODULES_CACHE=/tmp/dnatok-hf-modules
ENV TORCH_EXTENSIONS_DIR=/work/.torch-extensions
ENV TRANSFORMERS_VERBOSITY=warning
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/work:/work/src

COPY src/dnatok_bpe_kernel/dnatok_bpe.cu      /work/src/dnatok_bpe_kernel/dnatok_bpe.cu
COPY src/dnatok_bpe_kernel/dnatok_fast_lut.cu /work/src/dnatok_bpe_kernel/dnatok_fast_lut.cu
RUN mkdir -p /work/.hf-cache ${TORCH_EXTENSIONS_DIR} /work/results && \
    python3 -c "import torch; from torch.utils.cpp_extension import load; \
load(name='dnatok_bpe_v2', sources=['/work/src/dnatok_bpe_kernel/dnatok_bpe.cu'], extra_cflags=['-O3','-std=c++17','-fopenmp'], extra_ldflags=['-fopenmp'], extra_cuda_cflags=['-O3','--use_fast_math','-std=c++17','--expt-relaxed-constexpr'], build_directory='/work/.torch-extensions', verbose=False); \
load(name='dnatok_fast_lut_v3', sources=['/work/src/dnatok_bpe_kernel/dnatok_fast_lut.cu'], extra_cflags=['-O3','-std=c++17','-fopenmp'], extra_ldflags=['-fopenmp'], extra_cuda_cflags=['-O3','--use_fast_math','-std=c++17','--expt-relaxed-constexpr'], build_directory='/work/.torch-extensions', verbose=False); \
print('[dnatok] AOT multi-arch CUDA extensions pre-compiled OK')"

COPY src/                 /work/src/
COPY benchmarks/          /work/benchmarks/
COPY bio_examples/        /work/bio_examples/
COPY examples/            /work/examples/
COPY tests/               /work/tests/
COPY docker/smoke_test.sh /work/docker/smoke_test.sh
COPY pyproject.toml       /work/pyproject.toml
COPY setup.py             /work/setup.py
COPY README.md            /work/README.md
COPY LICENSE              /work/LICENSE
COPY CITATION.cff         /work/CITATION.cff

RUN pip install --no-cache-dir "pytest>=8.0" && \
    pip install --no-cache-dir --no-build-isolation --no-deps /work && \
    chmod +x /work/docker/smoke_test.sh && \
    chmod -R a+rX /work && chmod 1777 /work/.hf-cache ${TORCH_EXTENSIONS_DIR} /work/results

RUN dnatok --version && \
    dnatok doctor && \
    dnatok list-models > /dev/null && \
    echo "[dnatok] CLI and offline doctor verified"

WORKDIR /work
ENTRYPOINT []
CMD ["dnatok", "--help"]
