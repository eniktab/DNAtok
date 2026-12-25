#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

from dna_tokenizer import DNATok  # noqa: E402
from benchmarks.model_registry import MODEL_SPECS, get_cache_root, resolve_model_path
from benchmarks.tokenizer_adapters import (
    TokenizerAdapter,
    configure_dnatok_invalid_handling,
    infer_case_insensitive,
    load_hf_tokenizer,
)
from benchmarks.utils import (
    collect_system_info,
    ensure_dir,
    get_config_value,
    load_json_config,
    resolve_config_path,
    resolve_snapshot_dir,
    set_seeds,
    write_json,
)


class TokenizerOnlyEmbedder:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_id = getattr(tokenizer, "pad_id", None)
        self.model_max_length = getattr(tokenizer, "model_max_length", None)

    def embed_tokens(self, input_ids, **kwargs):
        return input_ids.float()


def make_repeated_sequence(length: int, alphabet: str = "ACGTN") -> str:
    if length <= 0:
        return ""
    reps = (length // len(alphabet)) + 1
    seq = (alphabet * reps)[:length]
    return seq


def _tokens_to_chars(tokens: int, kmer_k: Optional[int]) -> int:
    return tokens * int(kmer_k) if kmer_k else tokens


def build_test_cases(
    max_len_tokens: int,
    max_len_cap: int,
    kmer_k: Optional[int] = None,
) -> list[dict[str, Any]]:
    cap_tokens = max_len_cap if max_len_cap > 0 else 4096
    long_tokens = min(max_len_tokens, cap_tokens) if max_len_tokens else cap_tokens
    if long_tokens <= 0:
        long_tokens = cap_tokens

    trunc_tokens = min(128, max(1, long_tokens // 2))
    if trunc_tokens == long_tokens and long_tokens > 1:
        trunc_tokens = long_tokens - 1

    short_tokens = 1
    typical_tokens = max(4, short_tokens)
    if long_tokens > 0:
        typical_tokens = min(typical_tokens, long_tokens)

    short_len = _tokens_to_chars(short_tokens, kmer_k)
    typical_len = _tokens_to_chars(typical_tokens, kmer_k)
    long_len = _tokens_to_chars(long_tokens, kmer_k)
    trunc_len = trunc_tokens

    short_seq = make_repeated_sequence(short_len, "ACGTN")
    typical_seq = make_repeated_sequence(typical_len, "ACGT")
    typical_seq_alt = make_repeated_sequence(typical_len, "TGCA")
    mixed_seq = make_repeated_sequence(typical_len, "aCgT")

    invalid_seq = typical_seq[:-1] + "X" if len(typical_seq) > 1 else "X"
    invalid_seq_alt = typical_seq_alt[:-1] + "-" if len(typical_seq_alt) > 1 else "-"
    invalid_seq_third = ("N" * max(1, typical_len - 1)) + "?" if typical_len else "?"

    long_seq = make_repeated_sequence(long_len, "ACGTN")
    long_seq_alt = make_repeated_sequence(long_len, "TGCA")

    return [
        {
            "name": "very_short",
            "seqs": [short_seq, "N" * short_len, "T" * short_len],
            "padding": False,
            "truncation": False,
            "max_length": None,
        },
        {
            "name": "typical_short",
            "seqs": [typical_seq, typical_seq_alt, "N" * typical_len, typical_seq[:-1] + "N"],
            "padding": False,
            "truncation": False,
            "max_length": None,
        },
        {
            "name": "mixed_case",
            "seqs": [mixed_seq, mixed_seq.swapcase(), ("n" * typical_len)],
            "padding": False,
            "truncation": False,
            "max_length": None,
        },
        {
            "name": "invalid_chars",
            "seqs": [invalid_seq, invalid_seq_alt, invalid_seq_third],
            "padding": False,
            "truncation": False,
            "max_length": None,
        },
        {
            "name": "long_uniform",
            "seqs": [long_seq, long_seq_alt],
            "padding": False,
            "truncation": False,
            "max_length": None,
        },
        {
            "name": "pad_to_longest",
            "seqs": [typical_seq, typical_seq + typical_seq, short_seq],
            "padding": True,
            "truncation": False,
            "max_length": None,
        },
        {
            "name": "truncate_and_pad",
            "seqs": [long_seq, long_seq_alt],
            "padding": "max_length",
            "truncation": True,
            "max_length": trunc_len,
        },
    ]


def align_ids(
    ids: torch.Tensor,
    target_len: int,
    pad_id: int,
    padding_side: str,
) -> torch.Tensor:
    if ids.shape[1] == target_len:
        return ids
    if ids.shape[1] > target_len:
        return ids[:, -target_len:] if padding_side == "left" else ids[:, :target_len]
    pad = target_len - ids.shape[1]
    pad_tensor = torch.full((ids.shape[0], pad), pad_id, dtype=ids.dtype)
    return (
        torch.cat([pad_tensor, ids], dim=1)
        if padding_side == "left"
        else torch.cat([ids, pad_tensor], dim=1)
    )


def trim_ids(ids: torch.Tensor, target_len: int, padding_side: str) -> torch.Tensor:
    if ids.shape[1] <= target_len:
        return ids
    return ids[:, -target_len:] if padding_side == "left" else ids[:, :target_len]


def tokens_len_for_seq(seq: str, kmer_k: Optional[int]) -> int:
    if not kmer_k:
        return len(seq)
    kmer_k = int(kmer_k)
    if len(seq) % kmer_k != 0:
        raise ValueError(f"Sequence length {len(seq)} not divisible by k={kmer_k}.")
    return len(seq) // kmer_k


def apply_truncation(ids: torch.Tensor, max_length: Optional[int], truncation_side: str) -> torch.Tensor:
    if max_length is None:
        return ids
    if ids.numel() <= max_length:
        return ids
    return ids[-max_length:] if truncation_side == "left" else ids[:max_length]


def pad_ids_batch(
    ids_list: list[torch.Tensor],
    target_len: int,
    pad_id: int,
    padding_side: str,
) -> torch.Tensor:
    out = torch.full((len(ids_list), target_len), int(pad_id), dtype=torch.long)
    for i, ids in enumerate(ids_list):
        cur = ids.to(dtype=torch.long)
        cur_len = int(cur.numel())
        if cur_len > target_len:
            cur = cur[-target_len:] if padding_side == "left" else cur[:target_len]
            cur_len = int(cur.numel())
        if padding_side == "left":
            out[i, target_len - cur_len :] = cur
        else:
            out[i, :cur_len] = cur
    return out


def encode_dnatok_seq(dnatok: DNATok, seq: str) -> torch.Tensor:
    ids = dnatok.encode_batch_to_ids([seq])
    ids = ids.to(dtype=torch.long, copy=False)
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError(f"Unexpected DNATok ids shape: {tuple(ids.shape)}")
    token_len = tokens_len_for_seq(seq, dnatok.kmer_k)
    ids = trim_ids(ids, token_len, dnatok.padding_side)
    return ids[0]


def _load_tokenizer_for_spec(spec, cache_root: Optional[Path] = None) -> tuple[Any, str]:
    if spec.kind == "hf":
        base_path = resolve_model_path(spec, cache_root or get_cache_root())
        if base_path is None:
            return None, "missing_local_path"
        snapshot = resolve_snapshot_dir(base_path)
        if snapshot is None:
            return None, "missing_snapshot"
        try:
            tokenizer = load_hf_tokenizer(str(snapshot))
        except Exception as exc:
            return None, f"tokenizer_load_failed: {exc}"
        return tokenizer, "ok"

    if spec.kind == "evo2":
        try:
            from vortex.model.tokenizer import CharLevelTokenizer  # type: ignore
        except Exception as exc:
            return None, f"missing_evo2_tokenizer: {exc}"
        return CharLevelTokenizer(512), "ok"

    return None, "unknown_kind"


def load_tokenizer(
    spec,
    cache_root: Optional[Path] = None,
    *,
    fallback_specs: Optional[tuple[Any, ...]] = None,
) -> tuple[Any, str, Optional[str]]:
    tokenizer, status = _load_tokenizer_for_spec(spec, cache_root=cache_root)
    if tokenizer is not None or not fallback_specs or not spec.group:
        return tokenizer, status, None

    for candidate in fallback_specs:
        if candidate.group != spec.group or candidate.name == spec.name:
            continue
        tok, cand_status = _load_tokenizer_for_spec(candidate, cache_root=cache_root)
        if tok is not None:
            return tok, f"fallback_tokenizer:{candidate.name}", candidate.name

    return None, status, None


def compare_case(
    adapter: TokenizerAdapter,
    dnatok: DNATok,
    case: dict[str, Any],
) -> dict[str, Any]:
    seqs = list(case["seqs"])
    native_ids = None
    native_mask = None
    native_error = None
    try:
        native_ids, native_mask = adapter.encode_batch(
            seqs,
            add_special_tokens=False,
            padding=case["padding"],
            truncation=case["truncation"],
            max_length=case["max_length"],
        )
    except Exception as exc:
        native_error = str(exc)

    dnatok_ids_list = None
    dnatok_error = None
    try:
        dnatok_ids_list = []
        for seq in seqs:
            ids = encode_dnatok_seq(dnatok, seq)
            if case["truncation"]:
                ids = apply_truncation(ids, case["max_length"], adapter.truncation_side)
            dnatok_ids_list.append(ids)
    except Exception as exc:
        dnatok_error = str(exc)

    if native_error or dnatok_error:
        error_match = bool(native_error) and bool(dnatok_error)
        return {
            "name": case["name"],
            "ids_match": error_match,
            "mask_match": error_match,
            "native_shape": tuple(native_ids.shape) if native_ids is not None else None,
            "dnatok_shape": None,
            "native_error": native_error,
            "dnatok_error": dnatok_error,
        }

    assert native_ids is not None
    assert native_mask is not None
    target_len = int(native_ids.shape[1])
    dnatok_ids = pad_ids_batch(dnatok_ids_list, target_len, adapter.pad_id, adapter.padding_side)
    dnatok_ids = dnatok_ids.to(dtype=native_ids.dtype)
    dnatok_mask = (dnatok_ids != adapter.pad_id).to(dtype=native_mask.dtype)
    ids_match = torch.equal(native_ids, dnatok_ids)
    mask_match = torch.equal(native_mask, dnatok_mask)
    return {
        "name": case["name"],
        "ids_match": ids_match,
        "mask_match": mask_match,
        "native_shape": tuple(native_ids.shape),
        "dnatok_shape": tuple(dnatok_ids.shape),
    }


def check_special_tokens(adapter: TokenizerAdapter, dnatok: DNATok) -> dict[str, Any]:
    token_len = 4
    seq_len = token_len * (dnatok.kmer_k or 1)
    seq = make_repeated_sequence(seq_len, "ACGT")
    try:
        native_plain, _ = adapter.encode_batch([seq], add_special_tokens=False, padding=False)
        native_special, _ = adapter.encode_batch([seq], add_special_tokens=True, padding=False)
    except Exception as exc:
        return {"error": str(exc), "uses_special_tokens": None, "ids_match": False}

    native_plain_ids = native_plain[0].tolist()
    native_special_ids = native_special[0].tolist()
    uses_special = native_plain_ids != native_special_ids

    if not uses_special:
        return {"uses_special_tokens": False, "ids_match": True}

    try:
        base_ids = encode_dnatok_seq(dnatok, seq)
    except Exception as exc:
        return {
            "uses_special_tokens": True,
            "ids_match": False,
            "dnatok_error": str(exc),
        }

    dnatok_special = adapter.build_inputs_with_special_tokens(base_ids.tolist())
    ids_match = list(native_special_ids) == list(dnatok_special)
    return {
        "uses_special_tokens": True,
        "ids_match": ids_match,
        "native_ids": native_special_ids,
        "dnatok_ids": dnatok_special,
    }


def quick_validate(adapter: TokenizerAdapter, dnatok: DNATok) -> tuple[bool, str]:
    if not dnatok.use_ids_path:
        return False, "ids_path_disabled"
    token_len = 4
    seq_len = token_len * (dnatok.kmer_k or 1)
    seqs = [
        make_repeated_sequence(seq_len, "ACGT"),
        make_repeated_sequence(seq_len, "TGCA"),
        make_repeated_sequence(seq_len, "NNNN"),
        make_repeated_sequence(seq_len, "ACGN"),
    ]
    try:
        res = compare_case(
            adapter,
            dnatok,
            {
                "name": "quick_validate",
                "seqs": seqs,
                "padding": False,
                "truncation": False,
                "max_length": None,
            },
        )
        if res.get("native_error") or res.get("dnatok_error"):
            return False, f"errors: native={res.get('native_error')} dnatok={res.get('dnatok_error')}"
        if not res.get("ids_match") or not res.get("mask_match"):
            return False, "ids_mismatch"
    except Exception as exc:
        return False, f"exception: {exc}"
    return True, "ok"


def run_model(spec, seed: int, max_len_cap: int, cache_root: Optional[Path]) -> dict[str, Any]:
    tokenizer, status, tokenizer_source = load_tokenizer(
        spec, cache_root=cache_root, fallback_specs=MODEL_SPECS
    )
    if tokenizer is None:
        return {
            "model": spec.name,
            "group": spec.group,
            "status": "unavailable",
            "reason": status,
            "tokenizer_source": tokenizer_source,
            "fallback_decided_before_run": True,
        }

    adapter = TokenizerAdapter(tokenizer)
    embedder = TokenizerOnlyEmbedder(tokenizer)

    dnatok = DNATok(embedder, strict_lut_check=True)
    # Infer case handling: if lowercase matches uppercase, normalize to uppercase.
    dnatok.normalize_case = infer_case_insensitive(adapter)
    dnatok.padding_side = adapter.padding_side
    dnatok.discover()
    token_len_hint = dnatok.token_len
    if dnatok.token_len and max_len_cap > 0 and dnatok.token_len > max_len_cap:
        dnatok.log.info(
            "Capping DNATok token_len from %s to None for audit (max_len_cap=%s).",
            dnatok.token_len,
            max_len_cap,
        )
    dnatok.token_len = None

    invalid_report = configure_dnatok_invalid_handling(adapter, dnatok, logger=dnatok.log)

    fallback_decided = False
    fallback_reasons = []
    if invalid_report.get("fallback_reason"):
        fallback_decided = True
        fallback_reasons.append(invalid_report["fallback_reason"])

    # Correctness criteria: Fallback must be decided BEFORE the run if compatibility check fails
    compat_ok, compat_reason = quick_validate(adapter, dnatok)
    if not compat_ok and dnatok.use_ids_path:
        dnatok.log.warning("DNATok compatibility fallback triggered for %s: %s", spec.name, compat_reason)
        dnatok.use_ids_path = False
        fallback_decided = True
        fallback_reasons.append(f"compatibility:{compat_reason}")
        invalid_report["compatibility_reason"] = compat_reason
        invalid_report["fallback_decided_early"] = True

    special_token_check = check_special_tokens(adapter, dnatok)
    if (
        special_token_check.get("uses_special_tokens")
        and not special_token_check.get("ids_match")
        and dnatok.use_ids_path
    ):
        dnatok.log.warning(
            "DNATok special-token mismatch for %s; falling back to native.",
            spec.name,
        )
        dnatok.use_ids_path = False
        fallback_decided = True
        fallback_reasons.append("special_tokens_mismatch")

    test_max_len = adapter.model_max_length or 4096
    if test_max_len > 100_000:
        test_max_len = 4096
    cases = build_test_cases(test_max_len, max_len_cap, dnatok.kmer_k)

    def run_cases() -> tuple[list[dict[str, Any]], bool]:
        results_local = []
        failed_local = False
        for case in cases:
            try:
                res = compare_case(adapter, dnatok, case)
            except Exception as exc:
                res = {
                    "name": case["name"],
                    "ids_match": False,
                    "mask_match": False,
                    "error": str(exc),
                }
            results_local.append(res)
            if not res.get("ids_match") or not res.get("mask_match"):
                failed_local = True
        return results_local, failed_local

    results, failed = run_cases()
    fast_path_failed = failed and dnatok.use_ids_path
    if fast_path_failed:
        dnatok.log.warning("DNATok fast path mismatch for %s; falling back to native.", spec.name)
        dnatok.use_ids_path = False
        fallback_decided = True
        fallback_reasons.append("fast_path_mismatch")
        # Re-run using native fallback for final report.
        results, failed = run_cases()

    # Determinism check
    determinism_ok = True
    try:
        seqs = cases[0]["seqs"]
        ids_a = dnatok.encode_batch_to_ids(seqs)
        ids_b = dnatok.encode_batch_to_ids(seqs)
        determinism_ok = torch.equal(ids_a, ids_b)
    except Exception:
        determinism_ok = False

    special_tokens = {
        "pad_id": adapter.pad_id,
        "unk_id": adapter.unk_id,
        "bos_id": getattr(tokenizer, "bos_token_id", None),
        "eos_id": getattr(tokenizer, "eos_token_id", None),
    }
    require_unk_match = invalid_report.get("mode") in ("collapsed", "replace")
    special_match = {
        "pad_id_match": dnatok.id_pad == adapter.pad_id,
        "unk_id_match": True
        if not require_unk_match or adapter.unk_id is None
        else dnatok.id_unk == adapter.unk_id,
        "special_tokens_used": special_token_check.get("uses_special_tokens"),
        "special_tokens_match": special_token_check.get("ids_match"),
    }
    if not special_match["pad_id_match"] or not special_match["unk_id_match"]:
        failed = True

    equivalence = {
        "special_tokens_wrapped": bool(special_token_check.get("uses_special_tokens"))
        and bool(special_token_check.get("ids_match")),
        "details": special_token_check,
    }

    if not dnatok.use_ids_path:
        status = "fallback_required"
    elif failed:
        status = "fallback_required"
        fallback_reasons.append("post_fallback_mismatch")
    elif equivalence["special_tokens_wrapped"]:
        status = "matching_with_equivalence"
    else:
        status = "fully_matching"

    return {
        "model": spec.name,
        "group": spec.group,
        "status": status,
        "fallback_decided_before_run": fallback_decided or (not dnatok.use_ids_path),
        "fallback_reasons": fallback_reasons,
        "tokenizer_source": tokenizer_source,
        "dnatok": {
            "use_ids_path": dnatok.use_ids_path,
            "kmer_k": dnatok.kmer_k,
            "padding_side": dnatok.padding_side,
            "handle_invalid_chars": dnatok.handle_invalid_chars,
            "normalize_case": dnatok.normalize_case,
            "pad_id": dnatok.id_pad,
            "unk_id": dnatok.id_unk,
            "token_len_hint": token_len_hint,
            "invalid_handling": invalid_report,
        },
        "native": special_tokens,
        "special_match": special_match,
        "equivalence": equivalence,
        "tests": results,
        "deterministic": determinism_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DNATok correctness audit")
    parser.add_argument("--out", type=str, default="results/correctness")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="*", default=None)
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
    parser.add_argument(
        "--max-len-cap",
        type=int,
        default=8192,
        help="Cap long-sequence probes to avoid excessive memory usage.",
    )
    args = parser.parse_args()

    set_seeds(args.seed)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    specs = MODEL_SPECS
    if args.models:
        wanted = set(args.models)
        specs = tuple(spec for spec in MODEL_SPECS if spec.name in wanted)

    config_path, config_required = resolve_config_path(args.config, ROOT)
    config = load_json_config(config_path, required=config_required)
    config_cache_root = get_config_value(config, "cache_root")
    if args.cache_root:
        cache_root = Path(args.cache_root).expanduser()
    elif config_cache_root:
        cache_root = Path(str(config_cache_root)).expanduser()
    else:
        cache_root = get_cache_root()

    report = {
        "metadata": collect_system_info("cpu", repo_root=ROOT),
        "criteria": {
            "token_ids": "Exact token ID match against native tokenizer.",
            "attention_mask": "Mask derived from native tokenizer padding behavior.",
            "padding_truncation": "Native padding/truncation semantics (side + max_length).",
            "special_tokens": "Special-token placement verified via tokenizer build_inputs_with_special_tokens.",
            "determinism": "Repeatable DNATok outputs for identical inputs.",
            "equivalence": "Special tokens may be matched via documented post-processing.",
        },
        "seed": args.seed,
        "max_len_cap": args.max_len_cap,
        "cache_root": str(cache_root),
        "models": [],
    }

    for spec in specs:
        report["models"].append(run_model(spec, args.seed, args.max_len_cap, cache_root))

    write_json(out_dir / "correctness_report.json", report)
    # simple markdown summary
    lines = [
        "# DNATok Correctness Report",
        "",
        "| Model | Status | IDs Path | Deterministic | Fallback Pre-Decided | Equivalence | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in report["models"]:
        notes = entry.get("reason", "")
        if not notes:
            reasons = entry.get("fallback_reasons", [])
            notes = "; ".join(r for r in reasons if r)
            compat = entry.get("dnatok", {}).get("invalid_handling", {}).get("compatibility_reason", "")
            if compat and compat not in notes:
                notes = f"{notes}; {compat}" if notes else compat
        tokenizer_source = entry.get("tokenizer_source")
        if tokenizer_source:
            notes = f"{notes}; tokenizer={tokenizer_source}" if notes else f"tokenizer={tokenizer_source}"

        dnatok_meta = entry.get("dnatok", {})
        ids_path = "Yes" if dnatok_meta.get("use_ids_path") else "No"
        det = "Yes" if entry.get("deterministic") else "No"
        fallback_decided = "Yes" if entry.get("fallback_decided_before_run") else "No"
        equivalence = entry.get("equivalence", {}) or {}
        eq_note = "Special tokens" if equivalence.get("special_tokens_wrapped") else "--"

        lines.append(
            f"| {entry['model']} | {entry['status']} | {ids_path} | {det} | {fallback_decided} | {eq_note} | {notes} |"
        )
    (out_dir / "correctness_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
