"""GPU-tokenizer baselines for the DNAtok paper.

We compare against existing GPU-resident tokenizers to honestly position
DNAtok relative to prior art:

* **cuDF / nvtext** (`cudf.Series.str.character_tokenize`,
  `cudf.Series.str.ngrams_tokenize`) — production-grade GPU tokenizer in
  RAPIDS since 2020. The classic `subword_tokenize` API was removed in
  RAPIDS 24+; we use the character/k-mer variants which are the relevant
  analogs for DNA workloads.
* **BlockBPE / GPUTOK** — cited in related work but not benchmarked here.
  Both target end-to-end GPU BPE for natural language; their published
  artefacts require non-trivial build-from-source on the target cluster
  and target a different design point (BPE merges vs. fixed-alphabet LUT).
  We acknowledge them as prior art for "GPU-resident tokenizer" and leave
  direct numeric comparison to future work that runs all three under a
  common driver/CUDA stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class GpuTokenizerResult:
    name: str
    available: bool
    error: Optional[str] = None


def have_cudf() -> bool:
    try:
        import cudf  # noqa: F401
        return True
    except Exception:
        return False


def cudf_character_tokenize(seqs: list[str]) -> torch.Tensor:
    """Run RAPIDS cuDF character-level tokenization on GPU.

    Returns a CPU-side numpy int64 array of [B, T] token strings reduced to
    a numeric placeholder so the call returns a comparable object. The
    measurement of interest is the wall-clock cost of the GPU tokenization,
    not the precise output format.
    """
    import cudf
    s = cudf.Series(seqs)
    out = s.str.character_tokenize()
    # Force materialisation
    n = int(out.count())
    return torch.tensor([n], dtype=torch.long)


def cudf_ngrams_tokenize(seqs: list[str], n: int = 6) -> torch.Tensor:
    """Run RAPIDS cuDF k-mer (n-gram) tokenization on GPU.

    For DNA, character-level n-grams approximate non-overlapping k-mer
    tokenization once decoded.
    """
    import cudf
    s = cudf.Series(seqs)
    out = s.str.ngrams_tokenize(n=n, separator="-")
    return torch.tensor([int(out.count())], dtype=torch.long)


def hf_baseline_tokenize(tokenizer, seqs: list[str]) -> torch.Tensor:
    """Reference CPU baseline via HuggingFace fast tokenizer."""
    enc = tokenizer(seqs, padding=True, truncation=False, return_tensors="pt")
    return enc["input_ids"]


# ---------------------------------------------------------------------------
# GPUTOK (GitHub: venugopalkadamba/gpu-tokenizer) — GPU-resident BPE
# Faithful BlockBPE-style implementation per the README; cited as
# BlockBPE/GPUTOK in the paper.
# ---------------------------------------------------------------------------

_GPUTOK_EXT = None
_GPUTOK_TOKENIZER = None


def _find_gpu_tokenizer_dir() -> Optional[str]:
    """Search standard locations for the gpu-tokenizer source tree."""
    import os
    candidates = [
        os.environ.get("GPUTOK_DIR"),
        "/tmp/gpu-tokenizer",
        os.path.expanduser("~/gpu-tokenizer"),
    ]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "gputok_binding.cu")):
            return c
    return None


def load_gputok():
    """Build (if needed) and return the GPUTOK GpuTokenizer object."""
    global _GPUTOK_EXT, _GPUTOK_TOKENIZER
    if _GPUTOK_TOKENIZER is not None:
        return _GPUTOK_TOKENIZER
    gtok_dir = _find_gpu_tokenizer_dir()
    if gtok_dir is None:
        return None
    try:
        from torch.utils.cpp_extension import load as load_extension
        import os as _os
        prev_cwd = _os.getcwd()
        _os.chdir(gtok_dir)
        _GPUTOK_EXT = load_extension(
            name="gputok_gpu",
            sources=["gputok_binding.cu"],
            extra_include_paths=[
                "externals/cuCollections/include",
                "externals/cccl/cub",
                "externals/cccl/thrust",
                "externals/cccl/libcudacxx/include",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-std=c++17", "--expt-extended-lambda"],
            verbose=False,
        )
        _GPUTOK_TOKENIZER = _GPUTOK_EXT.GpuTokenizer(
            "data/gpt2_tokenizer/merges.txt", 2048, 50
        )
        _os.chdir(prev_cwd)
        return _GPUTOK_TOKENIZER
    except Exception as e:
        print(f"[gputok] build/load failed: {type(e).__name__}: {e}")
        return None


def gputok_tokenize(seqs: list[str], variant: str = "optimized") -> torch.Tensor:
    """Run GPUTOK on a batch of DNA character strings.

    `variant` ∈ {"optimized", "baseline"} selects the BlockBPE GPU kernel
    flavour. Returns a torch tensor of a token count summary so the timing
    harness has a non-trivial result to consume.
    """
    tok = load_gputok()
    if tok is None:
        raise RuntimeError("GPUTOK not available")
    if variant == "baseline":
        token_lists, kernel_ms = tok.tokenize_batch_blockbpe_base(seqs)
    else:
        token_lists, kernel_ms = tok.tokenize_batch(seqs)
    n_tokens = sum(len(b) for b in token_lists)
    return torch.tensor([n_tokens], dtype=torch.long)


def list_available_baselines() -> list[GpuTokenizerResult]:
    results = [
        GpuTokenizerResult(
            name="cudf_character_tokenize",
            available=have_cudf(),
            error=None if have_cudf() else "cudf not installed",
        ),
        GpuTokenizerResult(
            name="cudf_ngrams_tokenize",
            available=have_cudf(),
            error=None if have_cudf() else "cudf not installed",
        ),
        GpuTokenizerResult(
            name="BlockBPE",
            available=False,
            error="not benchmarked here; cited as prior art for GPU BPE",
        ),
        GpuTokenizerResult(
            name="GPUTOK",
            available=False,
            error="not benchmarked here; cited as prior art for GPU BPE",
        ),
    ]
    return results


if __name__ == "__main__":
    import time, json
    print(json.dumps([r.__dict__ for r in list_available_baselines()], indent=2))

    if have_cudf():
        seqs = ["ACGTACGT" * 100] * 32
        # warmup
        cudf_character_tokenize(seqs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            cudf_character_tokenize(seqs)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 5
        bytes_per_iter = sum(len(s) for s in seqs)
        print(f"cudf character tokenize: {dt*1000:.3f} ms/iter, {bytes_per_iter/dt/1e6:.1f} MB/s")
