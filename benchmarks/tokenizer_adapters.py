from __future__ import annotations

import json as _json
import os
from typing import Any, Optional, Sequence

import numpy as np
import torch
from transformers import AutoTokenizer

try:
    import dnatok_compat
    dnatok_compat.apply_compat_patches()
except ImportError:
    pass


def _maybe_int_seq(obj: Any) -> Optional[list[int]]:
    if obj is None:
        return None
    if isinstance(obj, (int, np.integer)):
        return [int(obj)]
    if isinstance(obj, torch.Tensor):
        flat = obj.reshape(-1).tolist()
        if all(isinstance(x, (int, np.integer)) for x in flat):
            return [int(x) for x in flat]
        return None
    if isinstance(obj, np.ndarray):
        flat = obj.reshape(-1)
        if all(isinstance(x, (int, np.integer)) for x in flat):
            return [int(x) for x in flat]
        return None
    if isinstance(obj, (list, tuple)):
        out = []
        for x in obj:
            if isinstance(x, (int, np.integer)):
                out.append(int(x))
            elif isinstance(x, torch.Tensor) and x.numel() == 1:
                val = x.reshape(-1)[0].item()
                out.append(int(val))
            else:
                return None
        return out
    return None


def _extract_ids(enc_obj: Any) -> Optional[list[int]]:
    for attr in ("ids", "input_ids"):
        ids_val = getattr(enc_obj, attr, None)
        ids_seq = _maybe_int_seq(ids_val)
        if ids_seq is not None:
            return ids_seq
    return _maybe_int_seq(enc_obj)


def _get_pad_id(tok: Any) -> int:
    for name in ("pad_token_id", "pad_id"):
        val = getattr(tok, name, None)
        if isinstance(val, int):
            return int(val)
    return 0


def _get_unk_id(tok: Any) -> Optional[int]:
    for name in ("unk_token_id", "unk_id", "unknown_token_id", "oov_token_id"):
        val = getattr(tok, name, None)
        if isinstance(val, int):
            return int(val)
    for token_str in ("<unk>", "[UNK]", "<oov>", "UNK", "unk"):
        fn = getattr(tok, "token_to_id", None)
        if callable(fn):
            try:
                out = fn(token_str)
                if isinstance(out, int):
                    return int(out)
            except Exception:
                pass
        fn = getattr(tok, "convert_tokens_to_ids", None)
        if callable(fn):
            try:
                out = fn(token_str)
                if isinstance(out, int):
                    return int(out)
            except Exception:
                pass
    return None


def _get_padding_side(tok: Any) -> str:
    side = getattr(tok, "padding_side", "right")
    if side not in ("left", "right"):
        return "right"
    return side


def _get_truncation_side(tok: Any) -> str:
    side = getattr(tok, "truncation_side", "right")
    if side not in ("left", "right"):
        return "right"
    return side


def load_hf_tokenizer(model_path: str, *, local_only: bool = True) -> Any:
    """Load HF or model-native tokenizer across all 15 SOTA genomic families.

    Key fairness guarantees:
      * Evo 2 uses the vectorised ``np.frombuffer(text.encode('utf-8'), uint8)``
        implementation matching upstream ``evo2.models.CharLevelTokenizer`` /
        ``vortex`` (never a Python per-character loop strawman).
      * ``HuggingFaceBio/Carbon-*`` loads with ``auto_dna_tags=True`` so pure
        DNA inputs activate its canonical ``<dna>...</dna>`` 6-mer mode rather
        than English Qwen3 BPE.
    """
    name_lower = str(model_path).lower()

    if "evo2" in name_lower:
        vocab_sz = 512
        cfg_path = os.path.join(model_path, "config.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as _f:
                    cfg = _json.load(_f)
                vocab_sz = int(cfg.get("vocab_size", 512))
            except Exception:
                pass
        from dnatok_compat import Evo2ByteTokenizer
        return Evo2ByteTokenizer(vocab_size=vocab_sz)

    extra_kwargs: dict[str, Any] = {}
    if "carbon" in name_lower:
        extra_kwargs["auto_dna_tags"] = True
    else:
        cfg_tok_path = os.path.join(model_path, "tokenizer_config.json")
        if os.path.exists(cfg_tok_path):
            try:
                with open(cfg_tok_path, encoding="utf-8") as _tf:
                    tcfg = _json.load(_tf)
                if tcfg.get("tokenizer_class") == "HybridDNATokenizer":
                    extra_kwargs["auto_dna_tags"] = True
            except Exception:
                pass

    try:
        return AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=local_only,
            **extra_kwargs,
        )
    except Exception as e:
        if local_only and os.environ.get("HF_HUB_OFFLINE", "0") not in ("1", "true"):
            try:
                return AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    local_files_only=False,
                    **extra_kwargs,
                )
            except Exception:
                pass
        if "hyena" in name_lower:
            try:
                from dnatok_compat import CharTokenizer
                return CharTokenizer()
            except ImportError:
                pass
        raise e


class TokenizerAdapter:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    @property
    def pad_id(self) -> int:
        return _get_pad_id(self.tokenizer)

    @property
    def unk_id(self) -> Optional[int]:
        return _get_unk_id(self.tokenizer)

    @property
    def padding_side(self) -> str:
        return _get_padding_side(self.tokenizer)

    @property
    def truncation_side(self) -> str:
        return _get_truncation_side(self.tokenizer)

    @property
    def model_max_length(self) -> Optional[int]:
        val = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(val, int) and val > 0:
            return int(val)
        return None

    def build_inputs_with_special_tokens(self, ids: Sequence[int]) -> list[int]:
        build_fn = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if callable(build_fn):
            try:
                out = build_fn(list(ids))
                if isinstance(out, (list, tuple)):
                    return [int(x) for x in out]
            except Exception:
                pass
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        out = []
        if isinstance(bos_id, int):
            out.append(int(bos_id))
        out.extend(int(x) for x in ids)
        if isinstance(eos_id, int):
            out.append(int(eos_id))
        return out

    def uses_special_tokens(self, ids: Sequence[int]) -> bool:
        try:
            with_special = self.build_inputs_with_special_tokens(ids)
        except Exception:
            return False
        return list(with_special) != list(ids)

    def encode_single(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        enc_single = getattr(self.tokenizer, "encode", None)
        if callable(enc_single):
            try:
                out = enc_single(text, add_special_tokens=add_special_tokens)
            except TypeError:
                out = enc_single(text)
            seq = _extract_ids(out)
            if seq is not None:
                return seq
        if callable(self.tokenizer):
            try:
                enc = self.tokenizer(
                    [text],
                    add_special_tokens=add_special_tokens,
                    padding=False,
                    truncation=False,
                    return_tensors=None,
                )
            except Exception:
                enc = None
            if enc is not None:
                ids = enc["input_ids"] if (hasattr(enc, "keys") and "input_ids" in enc) or (isinstance(enc, dict) and "input_ids" in enc) else enc
                if isinstance(ids, list) and ids and isinstance(ids[0], list):
                    return [int(x) for x in ids[0]]
                if isinstance(ids, list):
                    return [int(x) for x in ids]
        tok_fn = getattr(self.tokenizer, "tokenize", None)
        if callable(tok_fn):
            out = tok_fn(text)
            ids_seq = _maybe_int_seq(out)
            if ids_seq is not None:
                return ids_seq
            if isinstance(out, list):
                ids_out: list[int] = []
                for token in out:
                    if isinstance(token, str):
                        fn = getattr(self.tokenizer, "convert_tokens_to_ids", None)
                        ids_out.append(int(fn(token)) if callable(fn) else 0)
                    else:
                        ids_out.append(int(token))
                return ids_out
        return []

    def encode_batch(
        self,
        seqs: Sequence[str],
        *,
        add_special_tokens: bool = False,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if callable(self.tokenizer):
            try:
                enc = self.tokenizer(
                    list(seqs),
                    add_special_tokens=add_special_tokens,
                    padding=padding,
                    truncation=truncation,
                    max_length=max_length,
                    return_tensors="pt",
                )
                ids = enc["input_ids"]
                mask = enc.get("attention_mask")
                if mask is None:
                    if not padding:
                        mask = torch.ones_like(ids, dtype=torch.long)
                    else:
                        row_lens = torch.tensor(
                            [len(self.encode_single(s, add_special_tokens=add_special_tokens)) for s in seqs],
                            dtype=torch.long,
                        ).unsqueeze(1)
                        T_out = int(ids.shape[1])
                        cols = torch.arange(T_out, dtype=torch.long).unsqueeze(0)
                        mask_b = (cols >= (T_out - row_lens)) if self.padding_side == "left" else (cols < row_lens)
                        mask = mask_b.to(torch.long)
                return ids.to(dtype=torch.long), mask.to(dtype=torch.long)
            except Exception:
                pass

        ids_list: list[list[int]] = []
        for s in seqs:
            ids = self.encode_single(s, add_special_tokens=add_special_tokens)
            if truncation and max_length is not None and len(ids) > max_length:
                ids = ids[:max_length]
            ids_list.append([int(x) for x in ids])

        target_len = max((len(ids) for ids in ids_list), default=0)
        if padding == "max_length" and max_length is not None:
            target_len = max_length
        if padding is True and max_length is not None:
            target_len = max(target_len, max_length)

        pad_id = self.pad_id
        padded: list[list[int]] = []
        masks: list[list[int]] = []
        for row in ids_list:
            pad_len = max(0, target_len - len(row))
            if self.padding_side == "left":
                padded.append([pad_id] * pad_len + row)
                masks.append([0] * pad_len + [1] * len(row))
            else:
                padded.append(row + [pad_id] * pad_len)
                masks.append([1] * len(row) + [0] * pad_len)
        ids_tensor = torch.tensor(padded, dtype=torch.long)
        mask = torch.tensor(masks, dtype=torch.long)
        return ids_tensor, mask


def infer_case_insensitive(adapter: TokenizerAdapter) -> bool:
    try:
        upper = adapter.encode_single("ACGT", add_special_tokens=False)
        lower = adapter.encode_single("acgt", add_special_tokens=False)
        return bool(upper and upper == lower)
    except Exception:
        return False


def infer_invalid_char_handling(
    adapter: TokenizerAdapter,
    *,
    kmer_k: Optional[int] = None,
    invalid_chars: Sequence[str] = ("X", "Z", "?", "-"),
    probe_len: Optional[int] = None,
) -> dict[str, Any]:
    if probe_len is None:
        probe_len = 8 if kmer_k is None else max(8, int(kmer_k) * 2)
    probe_len = max(1, int(probe_len))
    prefix = "A" * (probe_len - 1)
    valid_seq = f"{prefix}N" if prefix else "N"
    valid_ids = adapter.encode_single(valid_seq, add_special_tokens=False)
    if not valid_ids:
        valid_ids = adapter.encode_single("N", add_special_tokens=False)

    samples: dict[str, Any] = {}
    diff_ids: list[int] = []
    classes: list[str] = []

    for ch in invalid_chars:
        seq = f"{prefix}{ch}" if prefix else ch
        ids = adapter.encode_single(seq, add_special_tokens=False)
        sample: dict[str, Any] = {"ids": ids}
        if not ids or not valid_ids or len(ids) != len(valid_ids):
            sample["class"] = "unknown"
            classes.append("unknown")
        else:
            diffs = [i for i, (a, b) in enumerate(zip(ids, valid_ids)) if a != b]
            if not diffs:
                sample["class"] = "replace"
                classes.append("replace")
            else:
                diff_vals = [ids[i] for i in diffs]
                if len(set(diff_vals)) == 1:
                    sample["class"] = "collapsed"
                    sample["diff_id"] = diff_vals[0]
                    diff_ids.append(diff_vals[0])
                    classes.append("collapsed")
                else:
                    sample["class"] = "distinct"
                    classes.append("distinct")
        samples[ch] = sample

    mode = "unknown"
    invalid_token_id: Optional[int] = None
    if "distinct" in classes:
        mode = "distinct"
    elif "unknown" in classes:
        mode = "unknown"
    elif "collapsed" in classes:
        if diff_ids and len(set(diff_ids)) == 1:
            mode = "collapsed"
            invalid_token_id = diff_ids[0]
        else:
            mode = "distinct"
    elif "replace" in classes:
        mode = "replace"

    return {
        "mode": mode,
        "invalid_token_id": invalid_token_id,
        "probe_len": probe_len,
        "samples": samples,
    }


def configure_dnatok_invalid_handling(
    adapter: TokenizerAdapter,
    dnatok: Any,
    *,
    logger: Optional[Any] = None,
) -> dict[str, Any]:
    report = infer_invalid_char_handling(adapter, kmer_k=getattr(dnatok, "kmer_k", None))
    report["kmer_lut_incomplete"] = getattr(dnatok, "kmer_lut_incomplete", False)
    mode = report["mode"]
    warning_reason: Optional[str] = None
    require_valid_chars = False

    if getattr(dnatok, "kmer_k", None) is not None and getattr(dnatok, "kmer_lut_incomplete", False):
        warning_reason = "kmer_lut_incomplete"
    elif getattr(dnatok, "kmer_k", None) is not None:
        if mode == "replace":
            dnatok.handle_invalid_chars = True
            dnatok.invalid_char_id = getattr(dnatok, "id_N", dnatok.invalid_char_id)
            if hasattr(dnatok, "kmer_invalid_policy"):
                dnatok.kmer_invalid_policy = "replace_with_n"
        elif mode == "collapsed":
            invalid_id = report.get("invalid_token_id")
            if invalid_id is None:
                warning_reason = "invalid_char_id_missing"
                require_valid_chars = True
            else:
                dnatok.handle_invalid_chars = True
                dnatok.invalid_char_id = int(invalid_id)
                if hasattr(dnatok, "kmer_invalid_policy"):
                    dnatok.kmer_invalid_policy = "map_to_unk"
        elif mode == "distinct":
            warning_reason = "kmer_invalid_distinct"
            require_valid_chars = True
        else:
            warning_reason = "invalid_char_handling_unknown"
            require_valid_chars = True
    else:
        if mode == "distinct":
            warning_reason = "invalid_char_distinct"
            require_valid_chars = True
        elif mode == "replace":
            dnatok.handle_invalid_chars = True
            dnatok.invalid_char_id = getattr(dnatok, "id_N", dnatok.invalid_char_id)
        elif mode == "collapsed":
            dnatok.handle_invalid_chars = True
            invalid_id = report.get("invalid_token_id")
            if invalid_id is not None:
                dnatok.invalid_char_id = int(invalid_id)
            elif getattr(dnatok, "id_unk", None) is not None:
                dnatok.invalid_char_id = dnatok.id_unk
            else:
                dnatok.invalid_char_id = getattr(dnatok, "id_N", dnatok.invalid_char_id)
        else:
            warning_reason = "invalid_char_handling_unknown"
            require_valid_chars = True

    if require_valid_chars:
        dnatok.require_valid_chars = True
        if logger:
            logger.warning(
                "DNATok invalid-char policy: fast path assumes valid A/C/G/T/N only; "
                "invalid chars will fall back to native tokenization."
            )
    if warning_reason:
        report["warning"] = warning_reason

    report["applied"] = {
        "handle_invalid_chars": getattr(dnatok, "handle_invalid_chars", None),
        "invalid_char_id": getattr(dnatok, "invalid_char_id", None),
        "kmer_invalid_policy": getattr(dnatok, "kmer_invalid_policy", None),
    }
    return report
