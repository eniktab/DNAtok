"""Setup script for DNAtok (`dnatok` package) with optional AOT CUDA extension building.

Default (`pip install dnatok` or `pip install .`):
  Builds a universal wheel including `.cu` sources for first-use JIT compilation
  on CUDA hosts and zero-dependency CPU fallback on macOS/Windows/CPU nodes.

Ahead-of-Time CUDA fatbin wheel (`DNATOK_BUILD_CUDA=1`):
  `DNATOK_BUILD_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0" pip install --no-build-isolation .`
  Compiles `dnatok_bpe_v2` and `dnatok_fast_lut_v3` C++17/CUDA extensions into
  ready-to-import binary modules for <1 ms startup without runtime `nvcc`.
"""
from __future__ import annotations

import os
import sys
from setuptools import setup


def _build_cuda_extensions():
    flag = os.environ.get("DNATOK_BUILD_CUDA", "0").strip().lower()
    if flag not in ("1", "true", "yes"):
        return [], {}
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    if sys.platform.startswith("linux"):
        cflags = ["-O3", "-std=c++17", "-fopenmp"]
        ldflags = ["-fopenmp"]
        cuda_cflags = [
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-Xcompiler=-fopenmp",
        ]
    else:
        cflags = ["-O3", "-std=c++17"]
        ldflags = []
        cuda_cflags = ["-O3", "--use_fast_math", "-std=c++17", "--expt-relaxed-constexpr"]

    exts = [
        CUDAExtension(
            name="dnatok_bpe_v2",
            sources=["src/dnatok_bpe_kernel/dnatok_bpe.cu"],
            extra_compile_args={"cxx": cflags, "nvcc": cuda_cflags},
            extra_link_args=ldflags,
        ),
        CUDAExtension(
            name="dnatok_fast_lut_v3",
            sources=["src/dnatok_bpe_kernel/dnatok_fast_lut.cu"],
            extra_compile_args={"cxx": cflags, "nvcc": cuda_cflags},
            extra_link_args=ldflags,
        ),
    ]
    return exts, {"build_ext": BuildExtension}


ext_modules, cmdclass = _build_cuda_extensions()
setup(ext_modules=ext_modules, cmdclass=cmdclass)
