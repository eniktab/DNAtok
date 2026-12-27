#!/usr/bin/env python3
"""Create-only Gadi copyq staging script for:
  1. The 10 newer 2024-2026 Hugging Face checkpoints not yet in
     `$DNATOK_HPC_STAGING_ROOT/hf-cache/hub/`, pinned to the exact
     40-character Git commit SHAs evaluated on GB10.
  2. Read-only Python package overlays (`pydeps_peers_x86_64` for 2026 Rust
     tokenizers `gigatoken`/`fastokens`/`tiktoken`/`bionumpy`, and
     `pydeps_v100_x86_64` with pinned `transformers==4.56.2`,
     `huggingface_hub==0.35.1`, `tokenizers==0.22.1`, `safetensors==0.6.2`,
     `pytest`, `pyyaml`, `nvidia-ml-py`, `einops`) so V100 CUDA 12.9 runs the
     exact same library versions without touching any shared Gadi virtualenv.

Zero deletions anywhere (strictly create-only under `$DNATOK_HPC_STAGING_ROOT`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PINNED_10_MODELS = [
    ("zhihan1996/DNABERT-S", "00e47f96cdea35e4b6f5df89e5419cbe47d490c6"),
    ("PoetschLab/GROVER", "6b223110f0d6963e849f55bc2a2f3cff0e38c7a4"),
    ("DOEJGI/GenomeOcean-100M", "44b24d0f3b2a6d5dd8a0113ebda51f1615374000"),
    ("RaphaelMourad/Mistral-DNA-v1-138M-hg38", "4c3c8c7b44fae10e63b5902d27c8699feeca7a56"),
    ("zehui127/Omni-DNA-116M", "8a602a8324e1c29aff91112a7b78cad841d4c9d5"),
    ("InstaDeepAI/segment_nt", "1048ad869036bb8e50a15d82b323ebeb52e8ab92"),
    ("GenerTeam/GENERator-v2-eukaryote-1.2b-base", "c41b0018da9ee13b9e96ee54647de8da381ccd72"),
    ("HuggingFaceBio/Carbon-500M", "2ac078d4dd6c79b5c1255b24b5c64a1982d97c74"),
    ("kuleshov-group/PlantCaduceus_l20", "d1b3c7d42abacce3125f0119adcec161fd8d59bd"),
    ("tattabio/gLM2_650M", "3c4037ae578193e1c012732e28ef24a54cdb15e5"),
]


def _install_overlay(py_bin: str, target_dir: Path, packages: list[str], extra_args: list[str] | None = None) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        py_bin, "-m", "pip", "install",
        "--no-cache-dir",
        "--target", str(target_dir),
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(packages)
    print(f"[STAGE-PIP] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--py312-bin", type=str, default="python3")
    args = ap.parse_args()

    run_root = args.run_root.resolve()
    allowed_prefix = os.environ.get("DNATOK_HPC_STAGING_ROOT", "")
    if allowed_prefix and not str(run_root).startswith(allowed_prefix):
        raise RuntimeError(f"Refusing path outside {allowed_prefix}: {run_root}")

    hf_hub_dir = run_root / "hf_extra" / "hub"
    hf_hub_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    manifest = []
    for repo_id, rev_sha in PINNED_10_MODELS:
        t0 = time.perf_counter()
        print(f"[STAGE-HF] Downloading {repo_id} @ {rev_sha} -> {hf_hub_dir}", flush=True)
        local_dir = snapshot_download(
            repo_id=repo_id,
            revision=rev_sha,
            cache_dir=str(hf_hub_dir),
        )
        dt = round(time.perf_counter() - t0, 2)
        print(f"[STAGE-HF OK] {repo_id} -> {local_dir} ({dt}s)", flush=True)
        manifest.append({"repo_id": repo_id, "revision": rev_sha, "snapshot_path": str(local_dir), "sec": dt})

    # Stage x86_64 Python 3.12 overlays for 2026 peers + V100 CUDA 12.9 stack
    peers_dir = run_root / "pydeps_peers_x86_64"
    if not (peers_dir / ".staged_ok").exists():
        _install_overlay(
            args.py312_bin,
            peers_dir,
            ["tiktoken", "regex", "bionumpy==1.0.14", "npstructures==0.2.19", "gigatoken", "fastokens"],
            extra_args=["--no-deps"],
        )
        (peers_dir / ".staged_ok").write_text("ok\n", encoding="utf-8")

    v100_dir = run_root / "pydeps_v100_x86_64"
    if not (v100_dir / ".staged_ok").exists():
        _install_overlay(
            args.py312_bin,
            v100_dir,
            [
                "transformers==4.56.2",
                "huggingface_hub==0.35.1",
                "tokenizers==0.22.1",
                "safetensors==0.6.2",
                "pyyaml",
                "tqdm",
                "packaging",
                "filelock",
                "fsspec",
                "requests",
                "urllib3",
                "certifi",
                "charset-normalizer",
                "idna",
                "hf-xet",
                "einops",
                "nvidia-ml-py",
                "pytest",
                "iniconfig",
                "pluggy",
            ],
            extra_args=["--no-deps"],
        )
        (v100_dir / ".staged_ok").write_text("ok\n", encoding="utf-8")

    manifest_path = run_root / "hf_extra" / "staging_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({"models": manifest}, indent=2), encoding="utf-8")
    print(f"[STAGE COMPLETE] All 10 HF models and x86_64 overlays staged cleanly under {run_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
