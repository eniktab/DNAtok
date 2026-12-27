# Changelog

All notable changes to **DNAtok** (`dnatok`) are documented in this file.

## [2.2.0] - 2026-12-28

### Added
- **Unified `dnatok` package distribution**: Install directly via `pip install dnatok` (`import dnatok`, CLI `dnatok`), with optional `DNATOK_BUILD_CUDA=1` ahead-of-time `CUDAExtension` fatbin builds (`dnatok_bpe_v2`, `dnatok_fast_lut_v3`).
- **`dnatok doctor` & `dnatok --version` CLI diagnostics**: Instant zero-network health check reporting Python, PyTorch, CUDA compute capability, AOT/JIT kernel readiness, and offline byte-LUT parity.
- **Public GHCR container (`ghcr.io/eniktab/dnatok:latest`) & dual Docker targets**: Compact redistributable `docker/Dockerfile` (~5 GB) alongside `docker/Dockerfile.ngc` (CUDA 13.0 / Grace Blackwell `sm_121` + `Evo 2`) and `docker/dnatok.def` (rootless HPC Apptainer), plus `/work/docker/smoke_test.sh --offline`.
- **Citation, archival, & CI automation**: Added `CITATION.cff`, `.zenodo.json`, `.github/workflows/tests.yml` (Linux + macOS Python 3.10–3.12 wheel verification), `.github/workflows/publish-pypi.yml`, `examples/dnatok_colab_quickstart.ipynb`, and `benchmarks/results_cross_gpu_v2/summary_mean_sd_iqr.csv`.
- **Cross-architecture `n = 5` benchmarks**: Completed and verified all 19 open-weight configurations across NVIDIA Grace Blackwell GB10 (`sm_121`), Hopper H200 (`sm_90`), and Ampere A100 (`sm_80`), achieving `0` token-ID or mask mismatches across all `399/399` seven-setting verification cells (`73,302` sequence evaluations, `37,487,886` non-pad tokens).

### Fixed
- Tracked `bio_examples/_data/download.py` in git and aligned `03_dnabert2_encode_ctcf/run.py` `N`-filtering (`<= 20%`) with the manuscript protocol.
- Added `Uppercase` normalizer compilation in `GPUTokBPEBackend` and prioritized CUDA BPE ahead of opt-in CPU `CachedLMMBPE` on GPU targets unless `prefer_lmm_cache=True`.
- Extended `discover()`'s 32-sequence $k$-mer parity gate to cover partial-$k$ tails (`4k + r`) and frame-shifting `N` transitions.
- Added actionable one-time `RuntimeWarning` when a CUDA GPU is detected without `nvcc` or precompiled CUDA extensions.

## [2.1.0] - 2026-12-25

### Added
- Self-contained C++17 `PyUnicode_IS_ASCII` zero-copy staging (`dnatok_bpe.cu`, `dnatok_fast_lut.cu`), dynamic causal-horizon wavefront BPE with `2.25 KB` Wave-0 shared-memory dimer LUT and adaptive 256/512-byte overlapping warp windows, single-pass fixed-frame and frame-shifting `[ACGT]{6}|N` 6-mer CUDA kernels, `dnatok.accelerate(tok)` drop-in wrapper, `dnatok.certify(tok)` SHA-256 certificates, `prefetch_batches()`, and `dnatok.io` (`FastaWindowStream`, `VcfRefAltStream`).

## [0.1.0] - 2024-12-06

### Added
- Initial ASCII byte-to-identifier lookup prototype and pinned H2D staging pipeline.

[2.2.0]: https://github.com/eniktab/DNAtok/releases/tag/v2.2.0
[2.1.0]: https://github.com/eniktab/DNAtok/compare/v0.1.0...v2.2.0
[0.1.0]: https://github.com/eniktab/DNAtok/commit/HEAD
