#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

# Apply HPC/Blackwell compatibility patches (must be before transformers)
try:
    import dnatok_compat
except ImportError:
    pass

from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM

from dna_tokenizer import DNATok  # noqa: E402
from benchmarks.model_registry import MODEL_SPECS, resolve_model_path, get_cache_root
from benchmarks.tokenizer_adapters import (
    TokenizerAdapter,
    configure_dnatok_invalid_handling,
    infer_case_insensitive,
    load_hf_tokenizer,
)
from benchmarks.utils import (
    CpuMonitor,
    GpuMonitor,
    collect_system_info,
    ensure_dir,
    get_config_value,
    load_json_config,
    resolve_config_path,
    resolve_snapshot_dir,
    set_seeds,
    write_json,
)

logger = logging.getLogger("dnatok.bench")


@dataclass
class Scenario:
    name: str
    batch_size: int
    seq_len: int
    emb_batch: int


STANDARD_CONFIGS = (
    Scenario("standard", 4096, 512, 4096),
    Scenario("large_batch", 8192, 512, 8192),
    Scenario("long_sequence", 2048, 2048, 2048),
)

BATCH_SWEEP = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
LENGTH_SWEEP = [64, 128, 256, 512, 1024, 2048, 4096, 8192]

REAL_MODEL_SCENARIOS = (
    Scenario("short_sequence", 16, 128, 16),
    Scenario("latency", 1, 512, 1),
    Scenario("throughput", 128, 1024, 128),
    Scenario("long_sequence", 16, 8192, 16),
    Scenario("ultra_long", 4, 16384, 4),
)


MICROBENCH_SCENARIOS = (
    Scenario("short", 2048, 256, 2048),
    Scenario("medium", 512, 1024, 512),
    Scenario("long", 128, 4096, 128),
)


METRIC_DEFINITIONS = {
    "throughput": "tokens_per_sec = tokens_per_iter / mean_latency_s; seqs_per_sec analogously.",
    "latency_s": "Per-iteration wall-clock time (mean/std/min/max/median) after warmup.",
    "data_prep": "Wall-clock time to generate synthetic sequences for a scenario.",
    "gpu_memory": "peak_allocated/reserved from torch allocator; mem_used_peak from NVML if available (else CUDA mem_get_info).",
    "gpu_utilization": "gpu_util_avg/peak from NVML sampling during timed window.",
    "cpu_utilization": "cpu_percent_avg/peak and rss_peak from psutil sampling during timed window.",
}


class MockEmbedder(torch.nn.Module):
    def __init__(self, tokenizer, embed_dim: int, device: str) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.embed_dim = embed_dim
        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size is None:
            try:
                vocab_size = len(tokenizer)
            except Exception:
                vocab_size = 8192
        self.embeddings = torch.nn.Embedding(int(vocab_size), embed_dim).to(device)
        self.model_max_length = getattr(tokenizer, "model_max_length", None)
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "pad_id", 0)

    def embed_tokens(self, input_ids, **kwargs):
        return self.embeddings(input_ids)


class HFEmbedder(torch.nn.Module):
    def __init__(self, model, tokenizer, device: str) -> None:
        super().__init__()
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "pad_id", 0)
        self.max_position_embeddings = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        emb_method = getattr(self.model, "get_input_embeddings", None)
        emb = None
        if callable(emb_method):
            try:
                emb = emb_method()
            except NotImplementedError:
                pass
        
        if emb is None:
            # Fallbacks
            # NTv3 specific:
            if hasattr(self.model, "core") and hasattr(self.model.core, "embed_layer"):
                emb = self.model.core.embed_layer
            # Generic BERT-like (NTv2 often works via get_input_embeddings but just in case):
            elif hasattr(self.model, "embeddings") and hasattr(self.model.embeddings, "word_embeddings"):
                emb = self.model.embeddings.word_embeddings

        self._embed = emb

    def embed_tokens(self, input_ids, **kwargs):
        if self._embed is None:
            raise RuntimeError("Unable to resolve input embedding layer.")
        return self._embed(input_ids)


class Evo2Adapter(torch.nn.Module):
    def __init__(self, evo2_model) -> None:
        super().__init__()
        self.model = evo2_model
        self.tokenizer = evo2_model.tokenizer
        self.pad_token_id = getattr(self.tokenizer, "pad_id", 0)
        inner = getattr(evo2_model, "model", None)
        self.max_position_embeddings = getattr(inner, "max_position_embeddings", None)
        self._embed = self._resolve_embed_fn(evo2_model)
        self._layer_name = self._infer_layer_name(inner or evo2_model)

    def _resolve_embed_fn(self, evo2_model):
        for obj in (evo2_model, getattr(evo2_model, "model", None)):
            if obj is None:
                continue
            for attr in ("embed_tokens", "tok_embeddings"):
                fn = getattr(obj, attr, None)
                if callable(fn):
                    return fn
            getter = getattr(obj, "get_input_embeddings", None)
            if callable(getter):
                emb = getter()
                if callable(emb):
                    return emb
            try:
                for name, module in obj.named_modules():
                    if "embed" in name and "token" in name and callable(module):
                        return module
            except Exception:
                pass
        return None

    def _infer_layer_name(self, obj):
        try:
            keys = list(obj.state_dict().keys())
        except Exception:
            return None
        for k in keys:
            if "embed" in k and k.endswith("weight"):
                return k.rsplit(".weight", 1)[0]
        return None

    def embed_tokens(self, input_ids, rc_invariant=False):
        if self._embed is not None:
            return self._embed(input_ids)
        if not self._layer_name:
            raise RuntimeError("Could not find Evo2 embedding layer; specify layer_name.")
        _, embeds = self.model(
            input_ids,
            return_embeddings=True,
            layer_names=[self._layer_name],
        )
        out = embeds[self._layer_name]
        return out.to(input_ids.device) if out.device != input_ids.device else out


def make_sequences(batch_size: int, seq_len: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("ACGT"), dtype="S1")
    # Vectorized generation: [B, L]
    indices = rng.integers(0, 4, size=(batch_size, seq_len))
    arr = alphabet[indices]
    # Convert to list of strings
    return [arr[i].tobytes().decode("ascii") for i in range(batch_size)]


def make_repeated_sequence(length: int, alphabet: str = "ACGTN") -> str:
    if length <= 0:
        return ""
    reps = (length // len(alphabet)) + 1
    return (alphabet * reps)[:length]


def sync_if_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize_latencies(latencies: list[float]) -> dict[str, float]:
    arr = np.array(latencies, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
        "median": float(np.median(arr)) if arr.size else 0.0,
    }


def build_single_metrics(duration_s: float, tokens_per_iter: int, seqs_per_iter: int) -> dict[str, Any]:
    latency_summary = summarize_latencies([duration_s])
    mean_latency = latency_summary["mean"] or 1e-9
    tokens_per_sec = tokens_per_iter / mean_latency
    seqs_per_sec = seqs_per_iter / mean_latency
    throughput_summary = summarize_latencies([tokens_per_sec])
    return {
        "label": "single",
        "latency_s": latency_summary,
        "tokens_per_sec": tokens_per_sec,
        "seqs_per_sec": seqs_per_sec,
        "tokens_per_sec_summary": throughput_summary,
        "tokens_per_sec_samples": [tokens_per_sec],
        "gpu": {},
        "cpu": {},
    }


def run_timed(
    label: str,
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    tokens_per_iter: int,
    seqs_per_iter: int,
    device: str,
) -> dict[str, Any]:
    logger.info(f"    [Timing] {label} (warmup={warmup}, iters={iters})")
    for _ in range(warmup):
        fn()
    sync_if_cuda(device)

    cpu_mon = CpuMonitor()
    gpu_mon = GpuMonitor() if device.startswith("cuda") and torch.cuda.is_available() else None

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    cpu_mon.start()
    if gpu_mon:
        gpu_mon.start()

    latencies = []
    for _ in range(iters):
        sync_if_cuda(device)
        start = time.perf_counter()
        fn()
        sync_if_cuda(device)
        latencies.append(time.perf_counter() - start)

    cpu_mon.stop()
    if gpu_mon:
        gpu_mon.stop()

    summary = summarize_latencies(latencies)
    mean_latency = summary["mean"] or 1e-9
    tokens_per_sec = tokens_per_iter / mean_latency
    seqs_per_sec = seqs_per_iter / mean_latency
    throughput_samples = [tokens_per_iter / max(1e-9, lat) for lat in latencies]
    throughput_summary = summarize_latencies(throughput_samples)

    gpu_metrics = {}
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_metrics["peak_allocated"] = int(torch.cuda.max_memory_allocated())
        gpu_metrics["peak_reserved"] = int(torch.cuda.max_memory_reserved())
    if gpu_mon:
        gpu_metrics.update(gpu_mon.summary())

    return {
        "label": label,
        "latency_s": summary,
        "tokens_per_sec": tokens_per_sec,
        "seqs_per_sec": seqs_per_sec,
        "tokens_per_sec_summary": throughput_summary,
        "tokens_per_sec_samples": throughput_samples,
        "gpu": gpu_metrics,
        "cpu": cpu_mon.summary(),
    }


def quick_validate(adapter: TokenizerAdapter, dnatok: DNATok) -> tuple[bool, str]:
    if not dnatok.use_ids_path:
        return False, "ids_path_disabled"
    token_len = 4
    seq_len = token_len * (dnatok.kmer_k or 1)
    seqs = [
        make_repeated_sequence(seq_len, "ACGT"),
        make_repeated_sequence(seq_len, "TGCA"),
    ]
    if not (dnatok.kmer_k and dnatok.kmer_lut_incomplete):
        seqs.extend(
            [
                make_repeated_sequence(seq_len, "NNNN"),
                make_repeated_sequence(seq_len, "ACGN"),
            ]
        )
    try:
        native_ids, _ = adapter.encode_batch(seqs, add_special_tokens=False, padding=False)
        fast_ids = dnatok.encode_batch_to_ids(seqs)
        if fast_ids.shape[1] != native_ids.shape[1]:
            if fast_ids.shape[1] > native_ids.shape[1]:
                fast_ids = (
                    fast_ids[:, -native_ids.shape[1] :]
                    if dnatok.padding_side == "left"
                    else fast_ids[:, : native_ids.shape[1]]
                )
            else:
                pad = native_ids.shape[1] - fast_ids.shape[1]
                pad_tensor = torch.full((fast_ids.shape[0], pad), adapter.pad_id, dtype=fast_ids.dtype)
                fast_ids = (
                    torch.cat([pad_tensor, fast_ids], dim=1)
                    if dnatok.padding_side == "left"
                    else torch.cat([fast_ids, pad_tensor], dim=1)
                )
        if not torch.equal(fast_ids.to(native_ids.dtype), native_ids):
            return False, "ids_mismatch"
    except Exception as exc:
        return False, f"exception: {exc}"
    return True, "ok"


def load_hf_model(
    spec,
    model_ref: str,
    device: str,
    dtype: Optional[torch.dtype],
    *,
    local_only: bool,
):
    def _load(requested_dtype: Optional[torch.dtype], local_only_override: bool, ref: str):
        if spec.auto_model == "AutoModelForCausalLM":
            return AutoModelForCausalLM.from_pretrained(
                ref, trust_remote_code=True, torch_dtype=requested_dtype, local_files_only=local_only_override
            )
        if spec.auto_model == "AutoModelForMaskedLM":
            return AutoModelForMaskedLM.from_pretrained(
                ref, trust_remote_code=True, torch_dtype=requested_dtype, local_files_only=local_only_override
            )
        return AutoModel.from_pretrained(
            ref, trust_remote_code=True, torch_dtype=requested_dtype, local_files_only=local_only_override
        )

    try:
        return _load(dtype, local_only, model_ref)
    except Exception as exc:
        exc_str = str(exc).lower()
        if dtype is not None and ("overflow" in exc_str or "half" in exc_str):
            logger.warning("Retrying model load in float32 due to potentially incompatible dtype: %s", exc)
            return _load(None, local_only, model_ref)
        
        # If configuration_*.py is missing, it might be that the local snapshot is incomplete
        # or we need to try loading without local_files_only if possible (not allowed here per args)
        # but we can try to find the config in a parent directory or neighbor if we have multiple snapshots.
        if "configuration_" in exc_str and "does not appear to have a file named" in exc_str:
            logger.error("Model configuration file missing in snapshot: %s. This model might fail to load.", model_ref)
        raise


def prepare_hf_components(
    spec,
    device: str,
    embedder_mode: str,
    embed_dim: int,
    cache_root: Optional[Path] = None,
    allow_downloads: bool = False,
):
    def _load_tokenizer_for(candidate):
        last_exc = None
        base_path = resolve_model_path(candidate, cache_root or get_cache_root())
        if base_path is None:
            if allow_downloads and candidate.hf_repo:
                try:
                    tokenizer = load_hf_tokenizer(candidate.hf_repo, local_only=False)
                    return tokenizer, candidate.hf_repo, "downloaded", False
                except Exception as exc:
                    return None, None, f"tokenizer_load_failed: {exc}", False
            return None, None, "missing_local_path", True
        snapshot = resolve_snapshot_dir(base_path)
        if snapshot is None:
            if allow_downloads and candidate.hf_repo:
                try:
                    tokenizer = load_hf_tokenizer(candidate.hf_repo, local_only=False)
                    return tokenizer, candidate.hf_repo, "downloaded", False
                except Exception as exc:
                    return None, None, f"tokenizer_load_failed: {exc}", False
            return None, None, "missing_snapshot", True
        try:
            tokenizer = load_hf_tokenizer(str(snapshot), local_only=True)
        except Exception as exc:
            last_exc = exc
        else:
            return tokenizer, str(snapshot), "ok", True

        if allow_downloads and candidate.hf_repo:
            try:
                tokenizer = load_hf_tokenizer(candidate.hf_repo, local_only=False)
                return tokenizer, candidate.hf_repo, "downloaded", False
            except Exception as exc:
                return None, None, f"tokenizer_load_failed: {exc}", False
        return None, None, f"tokenizer_load_failed: {last_exc}", True

    tokenizer, model_ref, status, local_only = _load_tokenizer_for(spec)
    tokenizer_source = spec.name
    if tokenizer is None and spec.group:
        for candidate in MODEL_SPECS:
            if candidate.group != spec.group or candidate.name == spec.name:
                continue
            tokenizer, model_ref, status, local_only = _load_tokenizer_for(candidate)
            if tokenizer is not None:
                tokenizer_source = candidate.name
                break

    if tokenizer is None:
        return None, None, status, None

    adapter = TokenizerAdapter(tokenizer)
    if embedder_mode == "mock":
        embedder = MockEmbedder(tokenizer, embed_dim, device)
        return adapter, embedder, "ok", tokenizer_source
    try:
        dtype = torch.float16 if device.startswith("cuda") else None
        model = load_hf_model(spec, model_ref, device, dtype, local_only=local_only)
    except Exception as exc:
        if allow_downloads and local_only and spec.hf_repo:
            try:
                model = load_hf_model(spec, spec.hf_repo, device, dtype, local_only=False)
            except Exception as exc_remote:
                return adapter, None, f"model_load_failed: {exc_remote}", tokenizer_source
        else:
            return adapter, None, f"model_load_failed: {exc}", tokenizer_source
    embedder = HFEmbedder(model, tokenizer, device)
    return adapter, embedder, "ok", tokenizer_source


def prepare_evo2_components(spec, device: str, embedder_mode: str, embed_dim: int):
    if embedder_mode == "mock":
        try:
            from vortex.model.tokenizer import CharLevelTokenizer  # type: ignore
        except Exception as exc:
            return None, None, f"missing_evo2_tokenizer:{exc}", None
        tokenizer = CharLevelTokenizer(512)
        adapter = TokenizerAdapter(tokenizer)
        embedder = MockEmbedder(tokenizer, embed_dim, device)
        return adapter, embedder, "ok", "CharLevelTokenizer"

    try:
        from evo2 import Evo2  # type: ignore
    except Exception as exc:
        return None, None, f"missing_evo2_package:{exc}", None

    try:
        evo2_model = Evo2(spec.evo2_name)
    except Exception as exc:
        return None, None, f"model_load_failed:{exc}", None

    adapter = TokenizerAdapter(evo2_model.tokenizer)
    embedder = Evo2Adapter(evo2_model).to(device)
    return adapter, embedder, "ok", spec.evo2_name


def run_microbench(tokenizer_path: str, device: str, args) -> dict[str, Any]:
    local_only = True
    tokenizer_ref = None
    path = Path(tokenizer_path)
    if path.exists():
        snapshot = resolve_snapshot_dir(path)
        if snapshot is None:
            raise RuntimeError(f"Tokenizer path missing snapshots: {tokenizer_path}")
        tokenizer_ref = str(snapshot)
        local_only = True
    elif args.allow_downloads:
        tokenizer_ref = tokenizer_path
        local_only = False
    else:
        raise RuntimeError(f"Tokenizer path missing snapshots: {tokenizer_path}")

    tokenizer = load_hf_tokenizer(str(tokenizer_ref), local_only=local_only)
    adapter = TokenizerAdapter(tokenizer)
    embedder = MockEmbedder(tokenizer, args.embed_dim, device)
    dnatok = DNATok(embedder)
    dnatok.normalize_case = infer_case_insensitive(adapter)
    dnatok.padding_side = adapter.padding_side
    dnatok.discover()
    invalid_report = configure_dnatok_invalid_handling(adapter, dnatok, logger=logger)
    if not dnatok.use_ids_path:
        logger.warning("DNATok IDs path disabled for microbench tokenizer; results will be native-bound.")

    results = []

    def run_data_prep_case(
        config: Scenario,
        tokens_per_iter: int,
        seqs_per_iter: int,
        config_meta: dict[str, Any],
        duration_s: float,
    ):
        results.append(
            {
                "suite": "microbench",
                "phase": "data_prep",
                "method": "sequence_generation",
                "config": config_meta,
                "metrics": build_single_metrics(duration_s, tokens_per_iter, seqs_per_iter),
            }
        )

    def run_encode_case(
        config: Scenario,
        seqs: list[str],
        tokens_per_iter: int,
        seqs_per_iter: int,
        config_meta: dict[str, Any],
    ):
        def hf_fn():
            adapter.encode_batch(
                seqs,
                add_special_tokens=False,
                padding=True,
                truncation=False,
                max_length=None,
            )

        results.append(
            {
                "suite": "microbench",
                "phase": "encode",
                "method": "hf_native",
                "config": config_meta,
                "metrics": run_timed(
                    f"encode_hf_{config.name}",
                    hf_fn,
                    warmup=args.warmup,
                    iters=args.iters,
                    tokens_per_iter=tokens_per_iter,
                    seqs_per_iter=seqs_per_iter,
                    device=device,
                ),
            }
        )

        def dnatok_encode_i64():
            dnatok.encode_batch_to_ids(seqs)

        def dnatok_stage_i64():
            dnatok.encode_batch_to_ids_staging(seqs, dtype=torch.long)

        def dnatok_stage_i32():
            dnatok.encode_batch_to_ids_staging(seqs, dtype=torch.int32)

        results.append(
            {
                "suite": "microbench",
                "phase": "encode",
                "method": "dnatok_encode_i64",
                "config": config_meta,
                "metrics": run_timed(
                    f"encode_dnatok_i64_{config.name}",
                    dnatok_encode_i64,
                    warmup=args.warmup,
                    iters=args.iters,
                    tokens_per_iter=tokens_per_iter,
                    seqs_per_iter=seqs_per_iter,
                    device=device,
                ),
            }
        )
        results.append(
            {
                "suite": "microbench",
                "phase": "encode",
                "method": "dnatok_staging_i64",
                "config": config_meta,
                "metrics": run_timed(
                    f"encode_dnatok_staging_i64_{config.name}",
                    dnatok_stage_i64,
                    warmup=args.warmup,
                    iters=args.iters,
                    tokens_per_iter=tokens_per_iter,
                    seqs_per_iter=seqs_per_iter,
                    device=device,
                ),
            }
        )
        results.append(
            {
                "suite": "microbench",
                "phase": "encode",
                "method": "dnatok_staging_i32",
                "config": config_meta,
                "metrics": run_timed(
                    f"encode_dnatok_staging_i32_{config.name}",
                    dnatok_stage_i32,
                    warmup=args.warmup,
                    iters=args.iters,
                    tokens_per_iter=tokens_per_iter,
                    seqs_per_iter=seqs_per_iter,
                    device=device,
                ),
            }
        )

    logger.info("Starting microbench scenarios...")
    for scenario in MICROBENCH_SCENARIOS:
        logger.info(f"Running scenario: {scenario.name} (L={scenario.seq_len}, B={scenario.batch_size})")
        
        config_meta = {
            "name": scenario.name,
            "seqlen": scenario.seq_len,
            "batch": scenario.batch_size,
        }
        tokens_per_iter = scenario.seq_len * scenario.batch_size
        seqs_per_iter = scenario.batch_size

        # Stage 0: Data Prep
        start_prep = time.time()
        seqs = make_sequences(scenario.batch_size, scenario.seq_len)
        duration_prep = time.time() - start_prep
        run_data_prep_case(scenario, tokens_per_iter, seqs_per_iter, config_meta, duration_prep)

        # Stage 1: Encode
        logger.info(f"  [{scenario.name}] Phase: Encode")
        run_encode_case(scenario, seqs, tokens_per_iter, seqs_per_iter, config_meta)

        # Stage 2: Embed (real or mock)
        logger.info(f"  [{scenario.name}] Phase: Embed ({args.embedder_mode})")
        def hf_embed():
            # In microbench, we don't have a real model, just a mock
            ids, _ = adapter.encode_batch(seqs, add_special_tokens=False, padding=True)
            embedder.embed_tokens(ids.to(device))

        results.append(
            {
                "suite": "microbench",
                "phase": "embed",
                "method": "hf_native",
                "config": config_meta,
                "metrics": run_timed(
                    f"embed_hf_{scenario.name}",
                    hf_embed,
                    warmup=args.warmup,
                    iters=args.iters,
                    tokens_per_iter=tokens_per_iter,
                    seqs_per_iter=seqs_per_iter,
                    device=device,
                ),
            }
        )

        def dnatok_embed():
            # embed_from_strings is a generator — must iterate to actually run
            for _ in dnatok.embed_from_strings(seqs, scenario.emb_batch, device=device):
                pass

        results.append(
            {
                "suite": "microbench",
                "phase": "embed",
                "method": "dnatok",
                "config": config_meta,
                "metrics": run_timed(
                    f"embed_dnatok_{scenario.name}",
                    dnatok_embed,
                    warmup=args.warmup,
                    iters=args.iters,
                    tokens_per_iter=tokens_per_iter,
                    seqs_per_iter=seqs_per_iter,
                    device=device,
                ),
            }
        )

    def run_h2d_case(
        config: Scenario,
        seqs: list[str],
        tokens_per_iter: int,
        seqs_per_iter: int,
        config_meta: dict[str, Any],
    ):
        hf_ids, _ = adapter.encode_batch(seqs, add_special_tokens=False, padding=True)
        staging_i64 = dnatok.encode_batch_to_ids_staging(seqs, dtype=torch.long)
        staging_i32 = dnatok.encode_batch_to_ids_staging(seqs, dtype=torch.int32)
        encode_i64 = dnatok.encode_batch_to_ids(seqs)

        def hf_h2d():
            _ = hf_ids.to(device, non_blocking=True)

        def staging_i64_h2d():
            _ = staging_i64.to(device, non_blocking=True)

        def staging_i32_h2d():
            _ = staging_i32.to(device, non_blocking=True)

        def encode_i64_h2d():
            _ = encode_i64.to(device, non_blocking=True)

        for method, fn in (
            ("hf_native", hf_h2d),
            ("dnatok_staging_i64", staging_i64_h2d),
            ("dnatok_staging_i32", staging_i32_h2d),
            ("dnatok_encode_i64", encode_i64_h2d),
        ):
            results.append(
                {
                    "suite": "microbench",
                    "phase": "h2d",
                    "method": method,
                    "config": config_meta,
                    "metrics": run_timed(
                        f"h2d_{method}_{config.name}",
                        fn,
                        warmup=args.warmup,
                        iters=args.iters,
                        tokens_per_iter=tokens_per_iter,
                        seqs_per_iter=seqs_per_iter,
                        device=device,
                    ),
                }
            )

    def run_e2e_case(
        config: Scenario,
        seqs: list[str],
        tokens_per_iter: int,
        seqs_per_iter: int,
        config_meta: dict[str, Any],
    ):
        def hf_e2e():
            ids, _ = adapter.encode_batch(seqs, add_special_tokens=False, padding=True)
            ids = ids.to(device, non_blocking=True)
            _ = embedder.embed_tokens(ids)

        results.append(
            {
                "suite": "microbench",
                "phase": "e2e",
                "method": "hf_native",
                "config": config_meta,
                "metrics": run_timed(
                    f"e2e_hf_{config.name}",
                    hf_e2e,
                    warmup=args.warmup,
                    iters=args.iters,
                    tokens_per_iter=tokens_per_iter,
                    seqs_per_iter=seqs_per_iter,
                    device=device,
                ),
            }
        )

        def run_dnatok(overlap: bool, int32: bool) -> Callable[[], None]:
            def _fn():
                dnatok.overlap_h2d_compute = overlap
                dnatok.prefer_int32_h2d = int32
                chunks = dnatok.embed_from_strings(
                    seqs,
                    emb_batch=config.emb_batch,
                    device=device,
                    path="auto",
                )
                for _ in chunks:
                    pass
            return _fn

        for name, overlap, int32 in (
            ("baseline", False, False),
            ("int32_only", False, True),
            ("overlap_only", True, False),
            ("int32_overlap", True, True),
        ):
            results.append(
                {
                    "suite": "microbench",
                    "phase": "e2e",
                    "method": f"dnatok_{name}",
                    "config": config_meta,
                    "metrics": run_timed(
                        f"e2e_dnatok_{name}_{config.name}",
                        run_dnatok(overlap, int32),
                        warmup=args.warmup,
                        iters=args.iters,
                        tokens_per_iter=tokens_per_iter,
                        seqs_per_iter=seqs_per_iter,
                        device=device,
                    ),
                }
            )

    configs = STANDARD_CONFIGS
    if args.smoke:
        configs = (Scenario("standard", 16, 128, 16),)

    for config in configs:
        seq_len_tokens = config.seq_len
        seq_len_chars = config.seq_len * dnatok.kmer_k if dnatok.kmer_k else config.seq_len
        tokens_per_iter = config.batch_size * seq_len_tokens
        seqs_per_iter = config.batch_size
        config_meta = config.__dict__.copy()
        config_meta["seq_len_tokens"] = seq_len_tokens
        config_meta["seq_len_chars"] = seq_len_chars

        start = time.perf_counter()
        seqs = make_sequences(config.batch_size, seq_len_chars, seed=args.seed)
        prep_s = time.perf_counter() - start
        run_data_prep_case(config, tokens_per_iter, seqs_per_iter, config_meta, prep_s)
        run_encode_case(config, seqs, tokens_per_iter, seqs_per_iter, config_meta)
        run_h2d_case(config, seqs, tokens_per_iter, seqs_per_iter, config_meta)
        run_e2e_case(config, seqs, tokens_per_iter, seqs_per_iter, config_meta)

    if not args.smoke:
        # sweeps for paper figures
        for batch in BATCH_SWEEP:
            config = Scenario("batch_sweep", batch, 512, batch)
            seq_len_tokens = config.seq_len
            seq_len_chars = config.seq_len * dnatok.kmer_k if dnatok.kmer_k else config.seq_len
            tokens_per_iter = config.batch_size * seq_len_tokens
            seqs_per_iter = config.batch_size
            config_meta = config.__dict__.copy()
            config_meta["seq_len_tokens"] = seq_len_tokens
            config_meta["seq_len_chars"] = seq_len_chars

            start = time.perf_counter()
            seqs = make_sequences(config.batch_size, seq_len_chars, seed=args.seed)
            prep_s = time.perf_counter() - start
            run_data_prep_case(config, tokens_per_iter, seqs_per_iter, config_meta, prep_s)
            run_encode_case(config, seqs, tokens_per_iter, seqs_per_iter, config_meta)
            run_e2e_case(config, seqs, tokens_per_iter, seqs_per_iter, config_meta)
        for length in LENGTH_SWEEP:
            config = Scenario("length_sweep", 2048, length, 2048)
            seq_len_tokens = config.seq_len
            seq_len_chars = config.seq_len * dnatok.kmer_k if dnatok.kmer_k else config.seq_len
            tokens_per_iter = config.batch_size * seq_len_tokens
            seqs_per_iter = config.batch_size
            config_meta = config.__dict__.copy()
            config_meta["seq_len_tokens"] = seq_len_tokens
            config_meta["seq_len_chars"] = seq_len_chars

            start = time.perf_counter()
            seqs = make_sequences(config.batch_size, seq_len_chars, seed=args.seed)
            prep_s = time.perf_counter() - start
            run_data_prep_case(config, tokens_per_iter, seqs_per_iter, config_meta, prep_s)
            run_encode_case(config, seqs, tokens_per_iter, seqs_per_iter, config_meta)
            run_e2e_case(config, seqs, tokens_per_iter, seqs_per_iter, config_meta)

    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        try:
            vocab_size = len(tokenizer)
        except Exception:
            vocab_size = None
    return {
        "metadata": collect_system_info(device, repo_root=ROOT),
        "definitions": METRIC_DEFINITIONS,
        "tokenizer_path": str(snapshot),
        "dnatok": {
            "use_ids_path": dnatok.use_ids_path,
            "kmer_k": dnatok.kmer_k,
            "invalid_handling": invalid_report,
        },
        "config": {
            "warmup": args.warmup,
            "iters": args.iters,
            "seed": args.seed,
            "embed_dim": args.embed_dim,
            "device": device,
            "vocab_size": vocab_size,
        },
        "results": results,
    }


def run_real_models(device: str, args, cache_root: Optional[Path] = None) -> dict[str, Any]:
    results = []
    specs = MODEL_SPECS
    if args.models:
        wanted = set(args.models)
        specs = tuple(spec for spec in MODEL_SPECS if spec.name in wanted)

    scenarios = REAL_MODEL_SCENARIOS
    if args.smoke:
        scenarios = (
            Scenario("latency", 2, 64, 2),
            Scenario("throughput", 4, 128, 4),
            Scenario("long_sequence", 2, 256, 2),
        )

    # Group by family
    from collections import defaultdict
    family_groups = defaultdict(list)
    for spec in specs:
        family_groups[spec.group or "Other"].append(spec)

    # Track unique tokenizers benchmarked per family to avoid duplicates
    # Store by (family, tokenizer_class_name, vocab_size, kmer_k)
    benchmarked_tokenizers = set()

    for idx, (family, group_specs) in enumerate(family_groups.items()):
        logger.info(f"--- Processing Model Family {idx+1}/{len(family_groups)}: {family} ---")
        for spec_idx, spec in enumerate(group_specs):
            logger.info(f"  -> Model {spec_idx+1}/{len(group_specs)}: {spec.name}")
            try:
                if spec.kind == "hf":
                    adapter, embedder, status, tokenizer_source = prepare_hf_components(
                        spec,
                        device,
                        args.embedder_mode,
                        args.embed_dim,
                        cache_root,
                        allow_downloads=args.allow_downloads,
                    )
                elif spec.kind == "evo2":
                    adapter, embedder, status, tokenizer_source = prepare_evo2_components(
                        spec, device, args.embedder_mode, args.embed_dim
                    )
                else:
                    results.append(
                        {
                            "suite": "real_models",
                            "model": spec.name,
                            "family": family,
                            "status": "unavailable",
                            "reason": f"unsupported_kind:{spec.kind}",
                        }
                    )
                    continue

                if adapter is None or embedder is None:
                    results.append(
                        {
                            "suite": "real_models",
                            "model": spec.name,
                            "family": family,
                            "status": "unavailable",
                            "reason": status,
                            "tokenizer_source": tokenizer_source,
                        }
                    )
                    continue

                model_max_len = adapter.model_max_length
                if model_max_len and model_max_len > 10_000_000:
                    model_max_len = None
                embed_max = getattr(embedder, "max_position_embeddings", None)
                if isinstance(embed_max, int) and embed_max > 0:
                    model_max_len = min(model_max_len, embed_max) if model_max_len else embed_max

                dnatok = DNATok(embedder)
                dnatok.normalize_case = infer_case_insensitive(adapter)
                dnatok.padding_side = adapter.padding_side
                dnatok.discover()
                invalid_report = configure_dnatok_invalid_handling(adapter, dnatok, logger=logger)

                dnatok_ok, dnatok_reason = quick_validate(adapter, dnatok)
                if not dnatok_ok and dnatok.use_ids_path:
                    logger.warning("DNATok compatibility fallback triggered for %s: %s", spec.name, dnatok_reason)
                if not dnatok_ok:
                    dnatok.use_ids_path = False
                if not dnatok_ok and invalid_report.get("fallback_reason"):
                    dnatok_reason = f"{dnatok_reason}; {invalid_report.get('fallback_reason')}"
                
                dnatok_meta = {
                    "use_ids_path": dnatok.use_ids_path,
                    "kmer_k": dnatok.kmer_k,
                    "padding_side": dnatok.padding_side,
                    "normalize_case": dnatok.normalize_case,
                    "token_len_hint": getattr(dnatok, "token_len", None),
                    "invalid_handling": invalid_report,
                    "tokenizer_source": tokenizer_source,
                }

                # Deduplication logic: identify tokenizer unique fingerprint within family
                tok_fingerprint = (
                    family,
                    adapter.tokenizer.__class__.__name__,
                    len(adapter.tokenizer) if hasattr(adapter.tokenizer, "__len__") else 0,
                    dnatok.kmer_k,
                )
                skip_tokenizer_bench = tok_fingerprint in benchmarked_tokenizers
                if not skip_tokenizer_bench:
                    benchmarked_tokenizers.add(tok_fingerprint)

                for scenario in scenarios:
                    requested_seq_len = scenario.seq_len
                    seq_len_tokens = requested_seq_len
                    if model_max_len:
                        seq_len_tokens = min(seq_len_tokens, model_max_len)
                    seq_len_chars = seq_len_tokens * dnatok.kmer_k if dnatok.kmer_k else seq_len_tokens
                    
                    start = time.perf_counter()
                    seqs = make_sequences(scenario.batch_size, seq_len_chars, seed=args.seed)
                    prep_s = time.perf_counter() - start
                    tokens_per_iter = scenario.batch_size * seq_len_tokens
                    seqs_per_iter = scenario.batch_size
                    scenario_meta = scenario.__dict__.copy()
                    scenario_meta.update({
                        "seq_len_tokens": seq_len_tokens,
                        "seq_len_chars": seq_len_chars,
                        "data_prep_s": prep_s,
                    })

                    # 1. Data Prep Metric (always)
                    results.append({
                        "suite": "real_models", "model": spec.name, "family": family,
                        "scenario": scenario_meta, "phase": "data_prep", "method": "sequence_generation",
                        "metrics": build_single_metrics(prep_s, tokens_per_iter, seqs_per_iter),
                    })

                    # 2. Tokenization Benchmarks (deduplicated)
                    if not skip_tokenizer_bench:
                        try:
                            # Native Encode
                            native_encode_metrics = run_timed(
                                f"encode_native_{spec.name}_{scenario.name}",
                                lambda: adapter.encode_batch(seqs, add_special_tokens=False, padding=True),
                                warmup=args.warmup, iters=args.iters,
                                tokens_per_iter=tokens_per_iter, seqs_per_iter=seqs_per_iter, device=device,
                            )
                            results.append({
                                "suite": "real_models", "model": spec.name, "family": family, "role": "tokenizer_representative",
                                "scenario": scenario_meta, "phase": "encode", "method": "native",
                                "metrics": native_encode_metrics,
                            })

                            # DNATok Encode
                            dnatok_encode_metrics = run_timed(
                                f"encode_dnatok_{spec.name}_{scenario.name}",
                                lambda: dnatok.encode_batch_to_ids(seqs),
                                warmup=args.warmup, iters=args.iters,
                                tokens_per_iter=tokens_per_iter, seqs_per_iter=seqs_per_iter, device=device,
                            )
                            results.append({
                                "suite": "real_models", "model": spec.name, "family": family, "role": "tokenizer_representative",
                                "scenario": scenario_meta, "phase": "encode",
                                "method": "dnatok" if dnatok_ok else "dnatok_fallback_native",
                                "dnatok_enabled": dnatok_ok, "dnatok_reason": dnatok_reason,
                                "metrics": dnatok_encode_metrics,
                            })
                        except Exception as e:
                            logger.error("Deduplicated tokenizer benchmark failed for %s (%s): %s", spec.name, family, e)

                    # 3. E2E Benchmarks (always per model, as weights/compute differ)
                    try:
                        def native_e2e():
                            ids, _ = adapter.encode_batch(seqs, add_special_tokens=False, padding=True)
                            ids = ids.to(device, non_blocking=True)
                            _ = embedder.embed_tokens(ids)
                        
                        native_metrics = run_timed(
                            f"native_e2e_{spec.name}_{scenario.name}",
                            native_e2e,
                            warmup=args.warmup, iters=args.iters,
                            tokens_per_iter=tokens_per_iter, seqs_per_iter=seqs_per_iter, device=device,
                        )
                        results.append({
                            "suite": "real_models", "model": spec.name, "family": family,
                            "scenario": scenario_meta, "phase": "e2e", "method": "native",
                            "metrics": native_metrics,
                        })
                    except Exception as e:
                        logger.error("Native E2E benchmark failed for %s (%s): %s", spec.name, family, e)

                    try:
                        def dnatok_e2e():
                            chunks = dnatok.embed_from_strings(
                                seqs, emb_batch=scenario.emb_batch, device=device, path="auto",
                            )
                            for _ in chunks: pass

                        dnatok_metrics = run_timed(
                            f"dnatok_e2e_{spec.name}_{scenario.name}",
                            dnatok_e2e,
                            warmup=args.warmup, iters=args.iters,
                            tokens_per_iter=tokens_per_iter, seqs_per_iter=seqs_per_iter, device=device,
                        )
                        results.append({
                            "suite": "real_models", "model": spec.name, "family": family,
                            "scenario": scenario_meta, "phase": "e2e",
                            "method": "dnatok" if dnatok_ok else "dnatok_fallback_native",
                            "dnatok_enabled": dnatok_ok, "dnatok_reason": dnatok_reason,
                            "metrics": dnatok_metrics,
                        })
                    except Exception as e:
                        logger.error("DNATok E2E benchmark failed for %s (%s): %s", spec.name, family, e)
            except Exception as e:
                logger.error("General failure during benchmark for %s (%s): %s", spec.name, family, e, exc_info=True)
                results.append({
                    "suite": "real_models", "model": spec.name, "family": family,
                    "status": "failed", "error": str(e),
                })

    return {
        "metadata": collect_system_info(device, repo_root=ROOT),
        "definitions": METRIC_DEFINITIONS,
        "config": {
            "warmup": args.warmup,
            "iters": args.iters,
            "seed": args.seed,
            "embed_dim": args.embed_dim,
            "device": device,
            "embedder_mode": args.embedder_mode,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DNATok benchmark suite")
    parser.add_argument("--suite", choices=["micro", "models", "full"], default="full")
    parser.add_argument("--out", type=str, default="results/benchmarks")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--embedder-mode", choices=["real", "mock"], default="real")
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--microbench-tokenizer", type=str, default=None)
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Allow HF downloads for missing models/tokenizers (disables local_files_only).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional JSON config file (dnatok_config.json) for cache paths.",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default=None,
        help="Override HF cache root used to resolve model snapshots.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    set_seeds(args.seed)

    out_dir = ensure_dir(Path(args.out))
    device = args.device
    config_path, config_required = resolve_config_path(args.config, ROOT)
    config = load_json_config(config_path, required=config_required)
    config_cache_root = get_config_value(config, "cache_root")
    if args.cache_root:
        cache_root = Path(args.cache_root).expanduser()
    elif config_cache_root:
        cache_root = Path(str(config_cache_root)).expanduser()
    else:
        cache_root = get_cache_root()

    if args.suite in ("micro", "full"):
        tokenizer_path = args.microbench_tokenizer
        if tokenizer_path is None:
            # Default to a local HF cache model if present, preferring NTv3/HyenaDNA.
            preferred = [
                "NTv3_100M_pre",
                "NTv3_100M_post",
                "HyenaDNA_small_32k",
                "Evo2_1b_base",
                "NTv2_2.5b",
            ]
            spec = None
            for name in preferred:
                cand = next((s for s in MODEL_SPECS if s.name == name), None)
                if cand is None:
                    continue
                if resolve_model_path(cand, cache_root) is not None:
                    spec = cand
                    break
            if spec is None:
                spec = next((s for s in MODEL_SPECS if s.kind == "hf"), None)
            if spec is None:
                raise RuntimeError("No HF models configured for microbench.")
            base_path = resolve_model_path(spec, cache_root)
            if base_path is None:
                raise RuntimeError("Default microbench tokenizer path missing.")
            tokenizer_path = str(base_path)
        micro = run_microbench(tokenizer_path, device, args)
        write_json(out_dir / "microbench.json", micro)

    if args.suite in ("models", "full"):
        models = run_real_models(device, args, cache_root)
        write_json(out_dir / "real_models.json", models)


if __name__ == "__main__":
    main()
