# DNAtok — Bit-exact GPU-native tokenization for genomic foundation models.
#
# Base: NVIDIA NGC PyTorch 25.11 (PyTorch 2.10, Triton 3.7, CUDA 13).
# Supports NVIDIA Ampere (A100/RTX 3090, sm_80/86), Ada (L40S/RTX 4090, sm_89),
# Hopper (H100/H200, sm_90), and Grace Blackwell (GB10/B200, sm_100/120/121),
# plus graceful CPU fallback on non-GPU hosts.
# Both CUDA C++17 extensions (dnatok_bpe.cu and dnatok_fast_lut.cu) compile
# directly against standard CUDA Toolkit <cub/cub.cuh> headers with zero
# external cuCollections repository requirement.

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.11-py3
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="DNAtok"
LABEL org.opencontainers.image.description="Bit-exact GPU-native tokenization across 16 genomic foundation-model families."
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.source="https://github.com/eniktab/DNAtok"

WORKDIR /work

COPY docker/requirements.txt        /tmp/requirements.txt
COPY docker/requirements-evo2.txt   /tmp/requirements-evo2.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir --no-build-isolation -r /tmp/requirements-evo2.txt

# Pre-compile multi-arch CUDA fatbins from .cu sources first so Docker layer
# caching preserves the AOT CUDA build across Python/CLI/test edits!
ARG TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0;10.0;12.0;12.1+PTX"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV TRITON_LIBCUDA_PATH="/.singularity.d/libs:/usr/local/cuda/compat/lib.real:/usr/lib/aarch64-linux-gnu:/usr/lib/x86_64-linux-gnu"
ENV HF_HOME=/tmp/dnatok-hf-cache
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

RUN pip install --no-cache-dir --no-build-isolation -e /work && \
    chmod +x /work/docker/smoke_test.sh && \
    chmod -R a+rX /work && chmod 1777 ${TORCH_EXTENSIONS_DIR} /work/results

RUN python3 -c "import dnatok, dnatok_compat; dnatok_compat.apply_compat_patches(include_importlib=True); from dna_tokenizer import DNATok; print('[dnatok] package import OK, version=', dnatok.__version__)" && \
    dnatok --help > /dev/null && \
    dnatok list-models > /dev/null && \
    echo "[dnatok] CLI entry point verified"

WORKDIR /work
ENTRYPOINT []
CMD ["dnatok", "--help"]
