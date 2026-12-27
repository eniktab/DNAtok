from __future__ import annotations

import dataclasses
import os
try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]
from pathlib import Path
from typing import Dict, Iterable, Optional


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "hf" or "evo2"
    hf_repo: Optional[str] = None
    group: Optional[str] = None
    auto_model: Optional[str] = None
    local_paths: Optional[tuple[str, ...]] = None
    evo2_name: Optional[str] = None
    notes: Optional[str] = None


class ConfigDiscovery:
    def __init__(self):
        self.config: Dict[str, str] = {}
        cfg_dir = Path(__file__).resolve().parent
        env_override = os.environ.get("DNATOK_REGISTRY_CONFIG")
        candidates: list[Path] = []
        if env_override:
            candidates.append(Path(env_override))
        candidates.append(cfg_dir / "hpc_model_config.local.yaml")

        for cfg_path in candidates:
            if cfg_path.exists():
                try:
                    if yaml is None:
                        break
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        raw_cfg = yaml.safe_load(f) or {}
                    self.config = {k: os.path.expandvars(str(v)) for k, v in raw_cfg.items()}
                    print(f"[ModelRegistry] Loaded registry config: {cfg_path}")
                    return
                except Exception as e:
                    print(f"[ModelRegistry] Config unreadable ({e}); using HF cache only.")
                    break

    def get_path(self, model_name: str, hf_repo: Optional[str] = None) -> Optional[str]:
        for key in (model_name, hf_repo):
            if key and key in self.config:
                return self.config[key]
        for key, path in self.config.items():
            if (model_name and key.lower() in model_name.lower()) or (
                hf_repo and key.lower() in hf_repo.lower()
            ):
                return path
        return None


_DISCOVERY = ConfigDiscovery()
HF_CACHE_DEFAULT = (
    os.environ.get("DNATOK_MODEL_CACHE_DIR")
    or os.environ.get("HF_HOME")
    or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface")
)


MODEL_SPECS: tuple[ModelSpec, ...] = (
    # ------------------------------------------------------------------
    # Regime 1: Subword BPE Genomic Foundation Models (8 SOTA families)
    # ------------------------------------------------------------------
    ModelSpec(
        name="DNABERT2_117M",
        kind="hf",
        hf_repo="zhihan1996/DNABERT-2-117M",
        group="DNABERT2",
        auto_model="AutoModel",
        notes="BPE (4,096 vocab); MosaicBERT encoder (ICLR 2024)",
    ),
    ModelSpec(
        name="DNABERT_S",
        kind="hf",
        hf_repo="zhihan1996/DNABERT-S",
        group="DNABERT_S",
        auto_model="AutoModel",
        notes="BPE (4,096 vocab); species-aware metagenomic encoder (2024)",
    ),
    ModelSpec(
        name="GROVER",
        kind="hf",
        hf_repo="PoetschLab/GROVER",
        group="GROVER",
        auto_model="AutoModelForMaskedLM",
        notes="Frequency-balanced human DNA BPE (610 vocab; Nat. Mach. Intell. 2024)",
    ),
    ModelSpec(
        name="GENA_LM_BERT_t2t",
        kind="hf",
        hf_repo="AIRI-Institute/gena-lm-bert-base-t2t",
        group="GENA",
        auto_model="AutoModel",
        notes="BPE (32,000 vocab + N{10,}->'-' normalizer; Nucleic Acids Res. 2025)",
    ),
    ModelSpec(
        name="GenomeOcean_100M",
        kind="hf",
        hf_repo="DOEJGI/GenomeOcean-100M",
        group="GenomeOcean",
        auto_model="AutoModelForCausalLM",
        notes="BPE (4,096 vocab); DOE JGI metagenomic Mistral causal LM (2025-2026)",
    ),
    ModelSpec(
        name="GenomeOcean_500M",
        kind="hf",
        hf_repo="DOEJGI/GenomeOcean-500M",
        group="GenomeOcean",
        auto_model="AutoModelForCausalLM",
        notes="BPE (4,096 vocab); DOE JGI 500M metagenomic causal LM (2025-2026)",
    ),
    ModelSpec(
        name="Mistral_DNA_138M",
        kind="hf",
        hf_repo="RaphaelMourad/Mistral-DNA-v1-138M-hg38",
        group="MistralDNA",
        auto_model="AutoModelForCausalLM",
        notes="BPE (4,096 vocab); human hg38 Mistral causal LM (2024-2025)",
    ),
    ModelSpec(
        name="Omni_DNA_116M",
        kind="hf",
        hf_repo="zehui127/Omni-DNA-116M",
        group="OmniDNA",
        auto_model="AutoModelForCausalLM",
        notes="BPE (4,096 vocab); OLMo autoregressive DNA foundation model (2025)",
    ),
    ModelSpec(
        name="METAGENE_1",
        kind="hf",
        hf_repo="metagene-ai/METAGENE-1",
        group="METAGENE",
        auto_model="AutoModelForCausalLM",
        notes="SentencePiece-style '_' BPE (1,024 vocab); 7B Llama-2 metagenomic FM (2025)",
    ),
    # ------------------------------------------------------------------
    # Regime 2: Fixed-Stride Non-Overlapping k-mer Models (4 SOTA families)
    # ------------------------------------------------------------------
    ModelSpec(
        name="NTv2_50M",
        kind="hf",
        hf_repo="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        group="NT",
        auto_model="AutoModelForMaskedLM",
        notes="6-mer (4,107 vocab, per-char N/tail expansion; Nat. Methods 2025)",
    ),
    ModelSpec(
        name="NTv2_500M",
        kind="hf",
        hf_repo="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        group="NT",
        auto_model="AutoModelForMaskedLM",
        notes="6-mer (4,107 vocab; 500M multi-species encoder; Nat. Methods 2025)",
    ),
    ModelSpec(
        name="SegmentNT",
        kind="hf",
        hf_repo="InstaDeepAI/segment_nt",
        group="SegmentNT",
        auto_model="AutoModel",
        notes="6-mer (4,107 vocab); base-resolution genomic segmentation (Nat. Methods 2025)",
    ),
    ModelSpec(
        name="GENERator_v2_1p2B",
        kind="hf",
        hf_repo="GenerTeam/GENERator-v2-eukaryote-1.2b-base",
        group="GENERator",
        auto_model="AutoModelForCausalLM",
        notes="6-mer (4,128 vocab, single-<oov> N/tail collapse); 1.2B eukaryotic causal LM (2025-2026)",
    ),
    ModelSpec(
        name="Carbon_500M",
        kind="hf",
        hf_repo="HuggingFaceBio/Carbon-500M",
        group="Carbon",
        auto_model="AutoModelForCausalLM",
        notes="Hybrid <dna>...</dna> 6-mer ('A'-padded partial tail; 155,776 vocab; 393 kbp ctx; 2026)",
    ),
    # ------------------------------------------------------------------
    # Regime 3: Single-Nucleotide & Mixed-Modality Character Models (6 SOTA families)
    # ------------------------------------------------------------------
    ModelSpec(
        name="NTv3_8M_pre",
        kind="hf",
        hf_repo="InstaDeepAI/NTv3_8M_pre",
        group="NTv3",
        auto_model="AutoModelForMaskedLM",
    ),
    ModelSpec(
        name="NTv3_100M_pre",
        kind="hf",
        hf_repo="InstaDeepAI/NTv3_100M_pre",
        group="NTv3",
        auto_model="AutoModelForMaskedLM",
    ),
    ModelSpec(
        name="NTv3_100M_post",
        kind="hf",
        hf_repo="InstaDeepAI/NTv3_100M_post",
        group="NTv3",
        auto_model="AutoModel",
    ),
    ModelSpec(
        name="NTv3_650M_post",
        kind="hf",
        hf_repo="InstaDeepAI/NTv3_650M_post",
        group="NTv3",
        auto_model="AutoModel",
    ),
    ModelSpec(
        name="NTv3_650M_post_131kb",
        kind="hf",
        hf_repo="InstaDeepAI/NTv3_650M_post_131kb",
        group="NTv3",
        auto_model="AutoModel",
        notes="Single-nucleotide U-Net long-context (131 kbp) variant",
    ),
    ModelSpec(
        name="HyenaDNA_tiny_1k",
        kind="hf",
        hf_repo="LongSafari/hyenadna-tiny-1k-seqlen-hf",
        group="Hyena",
        auto_model="AutoModelForCausalLM",
    ),
    ModelSpec(
        name="HyenaDNA_small_32k",
        kind="hf",
        hf_repo="LongSafari/hyenadna-small-32k-seqlen-hf",
        group="Hyena",
        auto_model="AutoModelForCausalLM",
    ),
    ModelSpec(
        name="HyenaDNA_medium_160k",
        kind="hf",
        hf_repo="LongSafari/hyenadna-medium-160k-seqlen-hf",
        group="Hyena",
        auto_model="AutoModelForCausalLM",
    ),
    ModelSpec(
        name="HyenaDNA_medium_450k",
        kind="hf",
        hf_repo="LongSafari/hyenadna-medium-450k-seqlen-hf",
        group="Hyena",
        auto_model="AutoModelForCausalLM",
    ),
    ModelSpec(
        name="HyenaDNA_large_1m",
        kind="hf",
        hf_repo="LongSafari/hyenadna-large-1m-seqlen-hf",
        group="Hyena",
        auto_model="AutoModelForCausalLM",
        notes="1 Mbp context single-nucleotide Hyena causal LM (NeurIPS 2023)",
    ),
    ModelSpec(
        name="Caduceus_ph_1k_4L",
        kind="hf",
        hf_repo="kuleshov-group/caduceus-ph_seqlen-1k_d_model-256_n_layer-4_lr-8e-3",
        group="Caduceus",
        auto_model="AutoModel",
        notes="RC-equivariant Mamba char-level (ICML 2024)",
    ),
    ModelSpec(
        name="Caduceus_ph_131k_16L",
        kind="hf",
        hf_repo="kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16",
        group="Caduceus",
        auto_model="AutoModel",
    ),
    ModelSpec(
        name="Caduceus_ps_131k_16L",
        kind="hf",
        hf_repo="kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16",
        group="Caduceus",
        auto_model="AutoModel",
        notes="RC-equivariant BiMamba PostNorm Sym (131 kbp; ICML 2024)",
    ),
    ModelSpec(
        name="PlantCaduceus_l20",
        kind="hf",
        hf_repo="kuleshov-group/PlantCaduceus_l20",
        group="PlantCaduceus",
        auto_model="AutoModel",
        notes="Cross-kingdom plant RC-equivariant Mamba single-nucleotide (2025)",
    ),
    ModelSpec(
        name="gLM2_650M",
        kind="hf",
        hf_repo="tattabio/gLM2_650M",
        group="gLM2",
        auto_model="AutoModel",
        notes="Case-sensitive mixed-modality genomic DNA (a/t/c/g) + CDS (A-Z) encoder (2024-2025)",
    ),
    ModelSpec(
        name="Evo2_1b_base",
        kind="hf",
        hf_repo="arcinstitute/evo2_1b_base",
        group="Evo1B",
        auto_model="AutoModelForCausalLM",
        notes="Byte-level ASCII (512 vocab; StripedHyena 2; Nature 2026)",
    ),
    ModelSpec(
        name="Evo2_7b",
        kind="evo2",
        hf_repo="arcinstitute/evo2_7b",
        evo2_name="evo2_7b",
        group="Evo2",
        notes="7B StripedHyena 2 byte-level model via official evo2/vortex package",
    ),
    ModelSpec(
        name="Evo2_40b",
        kind="evo2",
        hf_repo="arcinstitute/evo2_40b",
        evo2_name="evo2_40b",
        group="Evo2",
        notes="40B StripedHyena 2 byte-level model via official evo2/vortex package",
    ),
)


def hf_repo_to_cache_dir(hf_repo: str) -> str:
    return "models--" + hf_repo.replace("/", "--")


def get_cache_root() -> Path:
    for env in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        val = os.environ.get(env)
        if val:
            return Path(val)
    return Path(HF_CACHE_DEFAULT)


def _hf_snapshot_dir(repo_cache: Path) -> Optional[Path]:
    snaps = repo_cache / "snapshots"
    if not snaps.exists():
        return None
    candidates = sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for c in candidates:
        if (c / "config.json").exists() or (c / "tokenizer_config.json").exists():
            return c
    for c in candidates:
        if any(c.glob("*.json")) or any(c.glob("*.safetensors")):
            return c
    return candidates[0] if candidates else None


def iter_candidate_paths(spec: ModelSpec, cache_root: Path) -> Iterable[Path]:
    if spec.local_paths:
        for rel in spec.local_paths:
            rel_path = Path(rel)
            if rel_path.is_absolute():
                yield rel_path
            else:
                yield cache_root / rel_path
                yield cache_root / "hub" / rel_path
    if spec.hf_repo:
        cache_dir = hf_repo_to_cache_dir(spec.hf_repo)
        for base in (cache_root / cache_dir, cache_root / "hub" / cache_dir):
            if base.exists():
                snap = _hf_snapshot_dir(base)
                if snap is not None:
                    yield snap
                yield base


def resolve_model_path(spec: ModelSpec, cache_root: Optional[Path] = None) -> Optional[Path]:
    ext_path = _DISCOVERY.get_path(spec.name, spec.hf_repo)
    if ext_path and os.path.exists(ext_path):
        return Path(ext_path)

    roots = []
    if cache_root is not None:
        roots.append(Path(cache_root))
    else:
        roots.append(get_cache_root())
    for env_k in ("DNATOK_EXTRA_HF_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        raw = os.environ.get(env_k)
        if raw:
            for part in raw.split(":"):
                if part.strip():
                    roots.append(Path(part.strip()))
    if os.environ.get("DNATOK_MODEL_CACHE_DIR") and os.path.isdir(os.environ["DNATOK_MODEL_CACHE_DIR"]):
        roots.append(Path(os.environ["DNATOK_MODEL_CACHE_DIR"]))

    for root in roots:
        for path in iter_candidate_paths(spec, root):
            if path.exists():
                return path
    return None
