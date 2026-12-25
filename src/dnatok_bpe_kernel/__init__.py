"""DNA-specialised GPU BPE kernel — Python loader + wrapper (DNAtok v2 + v1 ablation).

DNAtok v2 (`dnatok_bpe.cu`) has ZERO external header dependencies beyond
standard PyTorch + CUDA 12/13 (`<cub/cub.cuh>`). The legacy `v1` kernel
(`dnatok_bpe_v1_legacy.cu`, retained strictly for head-to-head paper ablations
via `version="v1"`) uses `cuCollections` from `$GPUTOK_DIR` / `/opt/gpu-tokenizer`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

_THIS_DIR = Path(__file__).resolve().parent
_KERNEL_V2_SRC = str(_THIS_DIR / "dnatok_bpe.cu")
_KERNEL_V1_SRC = str(_THIS_DIR / "dnatok_bpe_v1_legacy.cu")
_FAST_LUT_SRC = str(_THIS_DIR / "dnatok_fast_lut.cu")


def _externals_for(root: str) -> list[str]:
    base = f"{root.rstrip('/')}/externals"
    return [
        f"{base}/cuCollections/include",
        f"{base}/cccl/cub",
        f"{base}/cccl/thrust",
        f"{base}/cccl/libcudacxx/include",
    ]


_DEFAULT_EXTERNALS: list[str] = []
_GPUTOK_DIR_ENV = os.environ.get("GPUTOK_DIR")
if _GPUTOK_DIR_ENV:
    _DEFAULT_EXTERNALS.extend(_externals_for(_GPUTOK_DIR_ENV))
for _cand in (
    "/g/data/te53/en9803/workspace/sync/ANU/gpu-tokenizer",
    "/opt/gpu-tokenizer",
):
    _DEFAULT_EXTERNALS.extend(_externals_for(_cand))


_extension_v2: Optional[Any] = None
_extension_v1: Optional[Any] = None
_extension_fast_lut: Optional[Any] = None
_INSTANCES: Dict[Tuple[Any, ...], Any] = {}
_FAST_LUT_INSTANCES: Dict[int, Any] = {}


def _resolve_externals() -> list[str]:
    return [p for p in _DEFAULT_EXTERNALS if os.path.isdir(p)]


def _omp_flags() -> Tuple[List[str], List[str]]:
    if sys.platform.startswith("linux"):
        return ["-O3", "-std=c++17", "-fopenmp"], ["-O3", "-std=c++17", "-Xcompiler=-fopenmp"]
    return ["-O3", "-std=c++17"], ["-O3", "-std=c++17"]


def _try_load_precompiled_so(ext_name: str) -> Optional[Any]:
    """Load an Ahead-of-Time (AOT) compiled CUDA extension `.so` directly via
    `importlib` without invoking `ninja` or acquiring filesystem write locks.

    Enables instant (<1 ms) startup and full GPU acceleration inside rootless
    `--user` Docker containers and read-only squashfs Apptainer `.sif` images.
    """
    import importlib
    import importlib.util

    if ext_name in sys.modules:
        return sys.modules[ext_name]
    try:
        return importlib.import_module(ext_name)
    except Exception:
        pass

    cand_roots: List[Path] = [_THIS_DIR]
    env_dir = os.environ.get("TORCH_EXTENSIONS_DIR")
    if env_dir:
        cand_roots.append(Path(env_dir))
    cand_roots.append(Path("/work/.torch-extensions"))

    for root in cand_roots:
        if not root.is_dir():
            continue
        direct = root / f"{ext_name}.so"
        matches = [direct] if direct.is_file() else sorted(root.rglob(f"{ext_name}*.so"))
        for so_path in matches:
            try:
                spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[ext_name] = mod
                    spec.loader.exec_module(mod)
                    return mod
            except Exception:
                continue
    return None


def _writable_jit_build_dir(ext_name: str) -> Optional[str]:
    """Return a writable JIT build directory when TORCH_EXTENSIONS_DIR is read-only."""
    env_dir = os.environ.get("TORCH_EXTENSIONS_DIR")
    if env_dir and (not os.path.isdir(env_dir) or not os.access(env_dir, os.W_OK)):
        uid = os.geteuid() if hasattr(os, "geteuid") else 0
        fb = Path(f"/tmp/dnatok-torch-ext-{uid}") / ext_name
        fb.mkdir(parents=True, exist_ok=True)
        return str(fb)
    return None


def _load_extension(version: str = "v2"):
    """Load pre-compiled AOT binary or JIT-compile the DNAtok BPE CUDA extension."""
    global _extension_v2, _extension_v1

    if version == "v2":
        if _extension_v2 is not None:
            return _extension_v2
        pre = _try_load_precompiled_so("dnatok_bpe_v2")
        if pre is not None:
            _extension_v2 = pre
            return _extension_v2
        from torch.utils.cpp_extension import load as load_extension
        cflags, cuda_cflags = _omp_flags()
        _extension_v2 = load_extension(
            name="dnatok_bpe_v2",
            sources=[_KERNEL_V2_SRC],
            extra_cflags=cflags,
            extra_cuda_cflags=cuda_cflags,
            build_directory=_writable_jit_build_dir("dnatok_bpe_v2"),
            verbose=False,
        )
        return _extension_v2

    if version == "v1":
        if _extension_v1 is not None:
            return _extension_v1
        if not os.path.isfile(_KERNEL_V1_SRC):
            raise RuntimeError(f"Legacy v1 kernel source not found at {_KERNEL_V1_SRC}")
        externals = _resolve_externals()
        if not externals:
            raise RuntimeError(
                "cuCollections / cccl headers not found for legacy v1 kernel. "
                "Set $GPUTOK_DIR or install under /opt/gpu-tokenizer."
            )
        disable_spec = os.environ.get("DNATOK_DISABLE_SPECULATIVE", "1") not in ("0", "", "false")
        cuda_cflags = ["-O3", "-std=c++17", "--expt-extended-lambda"]
        if disable_spec:
            cuda_cflags.append("-DDNATOK_DISABLE_SPECULATIVE=1")
            ext_name = "dnatok_bpe_v1_exact"
        else:
            ext_name = "dnatok_bpe_v1_spec"
        pre = _try_load_precompiled_so(ext_name)
        if pre is not None:
            _extension_v1 = pre
            return _extension_v1
        from torch.utils.cpp_extension import load as load_extension
        _extension_v1 = load_extension(
            name=ext_name,
            sources=[_KERNEL_V1_SRC],
            extra_include_paths=externals,
            extra_cflags=["-O3"],
            extra_cuda_cflags=cuda_cflags,
            build_directory=_writable_jit_build_dir(ext_name),
            verbose=False,
        )
        return _extension_v1

    raise ValueError(f"Unknown dnatok_bpe kernel version: {version!r}")


def get_fast_lut_kernel():
    """Return per-CUDA-device singleton of DNATokFastLUT (`dnatok_fast_lut.cu`)."""
    global _extension_fast_lut
    if not torch.cuda.is_available():
        return None
    dev_idx = int(torch.cuda.current_device())
    inst = _FAST_LUT_INSTANCES.get(dev_idx)
    if inst is not None:
        return inst
    if _extension_fast_lut is None:
        pre = _try_load_precompiled_so("dnatok_fast_lut_v3")
        if pre is not None:
            _extension_fast_lut = pre
        else:
            from torch.utils.cpp_extension import load as load_extension
            cflags, cuda_cflags = _omp_flags()
            _extension_fast_lut = load_extension(
                name="dnatok_fast_lut_v3",
                sources=[_FAST_LUT_SRC],
                extra_cflags=cflags,
                extra_cuda_cflags=cuda_cflags,
                build_directory=_writable_jit_build_dir("dnatok_fast_lut_v3"),
                verbose=False,
            )
    inst = _extension_fast_lut.DNATokFastLUT()
    _FAST_LUT_INSTANCES[dev_idx] = inst
    return inst


class DnatokBpeKernel:
    """Build-on-first-use wrapper around the DNA-specialised CUDA BPE kernel."""

    def __init__(
        self,
        merges_path: str,
        max_iters: int = 1024,
        *,
        version: str = "v2",
        byte_to_id_lut: Optional[List[int]] = None,
        pipeline_key: Optional[Any] = None,
    ) -> None:
        ext = _load_extension(version=version)
        dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        lut = list(byte_to_id_lut) if byte_to_id_lut is not None else list(range(256))
        lut_sig = hash(tuple(lut))
        key = (version, str(merges_path), int(dev_idx), int(lut_sig), pipeline_key)
        impl = _INSTANCES.get(key)
        if impl is None:
            impl = ext.DNATokBPE(merges_path, lut, int(max_iters))
            _INSTANCES[key] = impl
        self._impl = impl
        self.version = version

    def vocab_size(self) -> int:
        return int(self._impl.vocab_size())

    def id_to_token(self, idx: int) -> str:
        return self._impl.id_to_token(int(idx))

    def set_halo_multi_sm(self, enabled: bool) -> None:
        if hasattr(self._impl, "set_halo_multi_sm"):
            self._impl.set_halo_multi_sm(bool(enabled))

    def configure_pipeline(
        self,
        norm_spec: List[Tuple[int, int, int, str, str]],
        pretok_mode: int,
        pretok_delim_byte: int,
        remap_cpu: torch.Tensor,
        pad_id: int,
    ) -> None:
        self._impl.configure_pipeline(
            list(norm_spec),
            int(pretok_mode),
            int(pretok_delim_byte),
            remap_cpu,
            int(pad_id),
        )

    def encode_py_batch(
        self,
        py_seqs: List[str],
        *,
        left_pad: bool = False,
        fixed_max_cols: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        return self._impl.encode_py_batch(py_seqs, bool(left_pad), int(fixed_max_cols))

    def tokenize_batch(
        self,
        texts: List[str],
        *,
        clone: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of strings on GPU.

        Unless ``clone=True``, returns views into the persistent output
        workspace (preserved for low-level zero-alloc callers and existing
        contract tests). High-level ``GPUTokBPEBackend.encode_batch`` always
        materialises independent output tensors.
        """
        ids, lens = self._impl.tokenize_batch(list(texts))
        if clone:
            ids = ids.clone()
            lens = lens.clone()
        return ids, lens
