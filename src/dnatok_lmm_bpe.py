"""Opt-in cached bounded-horizon lookahead BPE encoder for DNATok.

Mathematical contract (Proposition 2):
  Unlike exact rank-iterative GPU BPE (`dnatok_bpe.cu`), fixed-window LMM
  lookup (`K = 2 * max_tok_len + 2`, `safety = max_tok_len`) is an OPT-IN
  bounded-context CPU streaming approximation (`DNATOK_LMM_ENABLE=1` or
  explicit `CachedLMMBPE(...)`). It is bit-identical to full-sequence BPE
  on prefix-isolated segments (`rem <= K` or separated by normalizer-invariant
  `N`-runs `>= n_guard_min`), whereas rare right-to-left rank-increasing
  overlap chains exceeding horizon `K` (minimal 9-bp witness: `"ACGTAGCAT"` at
  `L_max=3, K=8, safety=3`) can shift a window boundary. High-level `DNATok`
  therefore defaults strictly to 100% bit-exact GPU BPE / HF Rust BPE unless
  `enable_lmm_cache=True` (or `DNATOK_LMM_ENABLE=1`) is explicitly set.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re as _re
import struct
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

_MAGIC_V1 = b"DNATOK00"
_MAGIC_V2 = b"DNATOK02"
_VERSION_V2 = 2


def _read_tok_cfg(hf_tok: Any) -> Optional[Dict[str, Any]]:
    try:
        from gputok_bpe_backend import _read_tokenizer_json
        return _read_tokenizer_json(hf_tok)
    except Exception:
        backend = getattr(hf_tok, "backend_tokenizer", None)
        to_str = getattr(backend, "to_str", None)
        if callable(to_str):
            try:
                return json.loads(to_str())
            except Exception:
                pass
    return None


def _tokenizer_signature(
    vocab: Dict[str, int],
    cfg: Optional[Dict[str, Any]] = None,
) -> bytes:
    h = hashlib.sha256()
    for k in sorted(vocab.keys()):
        h.update(k.encode("utf-8"))
        h.update(b":")
        h.update(str(vocab[k]).encode("utf-8"))
        h.update(b"\n")
    if cfg is not None:
        m_cfg = cfg.get("model") or {}
        merges = m_cfg.get("merges") or []
        model_flags = {
            k: m_cfg.get(k)
            for k in ("type", "byte_fallback", "fuse_unk", "unk_token", "continuing_subword_prefix", "end_of_word_suffix")
        }
        h.update(b"---MERGES---\n")
        h.update(json.dumps(merges, sort_keys=True).encode("utf-8"))
        h.update(b"\n---NORM---\n")
        h.update(json.dumps(cfg.get("normalizer"), sort_keys=True).encode("utf-8"))
        h.update(b"\n---PRETOK---\n")
        h.update(json.dumps(cfg.get("pre_tokenizer"), sort_keys=True).encode("utf-8"))
        h.update(b"\n---ADDED---\n")
        h.update(json.dumps(cfg.get("added_tokens"), sort_keys=True).encode("utf-8"))
        h.update(b"\n---FLAGS---\n")
        h.update(json.dumps(model_flags, sort_keys=True).encode("utf-8"))
    return h.digest()


def _infer_n_guard_min(cfg: Optional[Dict[str, Any]], default_min: int = 8) -> int:
    """Derive safe N-run split threshold from normalizer regex (e.g. N{10,} -> 10)."""
    if not cfg:
        return default_min
    norm_str = json.dumps(cfg.get("normalizer") or {})
    best = default_min
    for m in _re.finditer(r"[Nn]\{(\d+),?\}", norm_str):
        try:
            best = max(best, int(m.group(1)))
        except ValueError:
            pass
    return best


def _save_cache_file(
    path: str,
    *,
    cache: Dict[str, Tuple[Tuple[int, ...], int]],
    final_cache: Dict[str, Tuple[int, ...]],
    n_run_cache: Dict[str, Tuple[int, ...]],
    K: int,
    safety: int,
    vocab: Dict[str, int],
    cfg: Optional[Dict[str, Any]] = None,
    sp_prefix: Optional[str] = None,
) -> Tuple[int, int]:
    sp_bytes = (sp_prefix or "").encode("utf-8")
    sig = _tokenizer_signature(vocab, cfg)

    records: List[bytes] = []
    for key, (emitted, advance) in cache.items():
        kb = key.encode("utf-8")
        if len(kb) > 65535 or advance > 65535:
            continue
        rec = io.BytesIO()
        rec.write(b"\x00")
        rec.write(struct.pack("<H", len(kb)))
        rec.write(kb)
        rec.write(struct.pack("<H", int(advance)))
        rec.write(struct.pack("<H", len(emitted)))
        if emitted:
            rec.write(struct.pack(f"<{len(emitted)}I", *[int(t) for t in emitted]))
        records.append(rec.getvalue())

    for key, emitted in final_cache.items():
        kb = key.encode("utf-8")
        if len(kb) > 65535:
            continue
        rec = io.BytesIO()
        rec.write(b"\x01")
        rec.write(struct.pack("<H", len(kb)))
        rec.write(kb)
        rec.write(struct.pack("<H", 0))
        rec.write(struct.pack("<H", len(emitted)))
        if emitted:
            rec.write(struct.pack(f"<{len(emitted)}I", *[int(t) for t in emitted]))
        records.append(rec.getvalue())

    for key, emitted in n_run_cache.items():
        kb = key.encode("utf-8")
        if len(kb) > 65535:
            continue
        rec = io.BytesIO()
        rec.write(b"\x02")
        rec.write(struct.pack("<H", len(kb)))
        rec.write(kb)
        rec.write(struct.pack("<H", 0))
        rec.write(struct.pack("<H", len(emitted)))
        if emitted:
            rec.write(struct.pack(f"<{len(emitted)}I", *[int(t) for t in emitted]))
        records.append(rec.getvalue())

    buf = io.BytesIO()
    buf.write(_MAGIC_V2)
    buf.write(struct.pack("<I", _VERSION_V2))
    buf.write(struct.pack("<I", int(K)))
    buf.write(struct.pack("<I", int(safety)))
    buf.write(struct.pack("<Q", len(records)))
    buf.write(struct.pack("<H", len(sp_bytes)))
    buf.write(sp_bytes)
    buf.write(sig)
    for r in records:
        buf.write(r)

    data = buf.getvalue()
    out_p = Path(path)
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing cache file: {out_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "xb") as f:
        f.write(data)
    return len(data), len(records)


def _load_cache_file(
    path: str,
    vocab: Dict[str, int],
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[
    Dict[str, Tuple[Tuple[int, ...], int]],
    Dict[str, Tuple[int, ...]],
    Dict[str, Tuple[int, ...]],
    int,
    int,
    Optional[str],
]:
    data = Path(path).read_bytes()
    buf = io.BytesIO(data)
    magic = buf.read(8)

    if magic == _MAGIC_V2:
        (version,) = struct.unpack("<I", buf.read(4))
        if version != _VERSION_V2:
            raise ValueError(f"unsupported version: {version}")
        (K,) = struct.unpack("<I", buf.read(4))
        (safety,) = struct.unpack("<I", buf.read(4))
        (n_entries,) = struct.unpack("<Q", buf.read(8))
        (sp_len,) = struct.unpack("<H", buf.read(2))
        sp_prefix = buf.read(sp_len).decode("utf-8") if sp_len > 0 else None
        file_sig = buf.read(32)
        cur_sig = _tokenizer_signature(vocab, cfg)
        if file_sig != cur_sig:
            raise ValueError("tokenizer signature mismatch — cache built for a different tokenizer")
        cache: Dict[str, Tuple[Tuple[int, ...], int]] = {}
        final_cache: Dict[str, Tuple[int, ...]] = {}
        n_run_cache: Dict[str, Tuple[int, ...]] = {}
        for _ in range(n_entries):
            t = buf.read(1)
            if not t:
                break
            (key_len,) = struct.unpack("<H", buf.read(2))
            key = buf.read(key_len).decode("utf-8")
            (advance,) = struct.unpack("<H", buf.read(2))
            (n_emit,) = struct.unpack("<H", buf.read(2))
            emitted = struct.unpack(f"<{n_emit}I", buf.read(n_emit * 4)) if n_emit else ()
            if t == b"\x00":
                cache[key] = (tuple(emitted), advance)
            elif t == b"\x01":
                final_cache[key] = tuple(emitted)
            elif t == b"\x02":
                n_run_cache[key] = tuple(emitted)
        return cache, final_cache, n_run_cache, K, safety, sp_prefix

    if magic == _MAGIC_V1:
        (version,) = struct.unpack("<I", buf.read(4))
        if version != 1:
            raise ValueError(f"unsupported v1 version: {version}")
        (K,) = struct.unpack("<I", buf.read(4))
        (safety,) = struct.unpack("<I", buf.read(4))
        (n_entries,) = struct.unpack("<Q", buf.read(8))
        buf.read(4)
        (sp_marker,) = struct.unpack("<H", buf.read(2))
        buf.read(6)
        file_sig = buf.read(32)
        if file_sig != _tokenizer_signature(vocab, None):
            raise ValueError("vocab signature mismatch — cache built for a different vocab")
        sp_prefix = chr(sp_marker) if sp_marker != 0 else None
        cache = {}
        final_cache = {}
        for _ in range(n_entries):
            t = buf.read(1)
            if not t:
                break
            (key_len,) = struct.unpack("<B", buf.read(1))
            key = buf.read(key_len).decode("utf-8")
            (advance,) = struct.unpack("<B", buf.read(1))
            (n_emit,) = struct.unpack("<H", buf.read(2))
            emitted = struct.unpack(f"<{n_emit}I", buf.read(n_emit * 4)) if n_emit else ()
            if t == b"\x00":
                cache[key] = (tuple(emitted), advance)
            else:
                final_cache[key] = tuple(emitted)
        return cache, final_cache, {}, K, safety, sp_prefix

    raise ValueError(f"bad magic: {magic!r}")


def _split_on_n_runs(seq: str, min_n: int = 8) -> List[Tuple[str, str]]:
    """Split ``seq`` ONLY at contiguous N/n runs of length ``>= min_n``.

    Crucially, short N runs (``1 <= run_len < min_n``) MUST remain inside the
    surrounding ``signal`` segment; splitting around single ``N`` bases
    previously injected artificial hard BPE barriers on ``"ACGTNACGT"`` and
    corrupted ``GENA-LM`` ``N^8``/``N^9`` sequences.
    """
    if not seq:
        return []
    if min_n <= 0:
        return [("signal", seq)]
    out: List[Tuple[str, str]] = []
    n = len(seq)
    seg_start = 0
    i = 0
    while i < n:
        if seq[i] in ("N", "n"):
            ch = seq[i]
            k = i + 1
            while k < n and seq[k] == ch:
                k += 1
            if (k - i) >= min_n:
                if i > seg_start:
                    out.append(("signal", seq[seg_start:i]))
                out.append(("N_run", seq[i:k]))
                seg_start = k
            i = k
        else:
            i += 1
    if seg_start < n:
        out.append(("signal", seq[seg_start:n]))
    return out


def auto_detect_sp_prefix(vocab: Dict[str, int]) -> Optional[str]:
    for cand in ("▁", "_", "Ġ"):
        n_with_prefix = 0
        n_with_internal = 0
        for k in vocab:
            if (k.startswith("[") and k.endswith("]")) or (k.startswith("<") and k.endswith(">")):
                continue
            if cand in k:
                if k.startswith(cand):
                    n_with_prefix += 1
                    if cand in k[1:]:
                        n_with_internal += 1
                else:
                    n_with_internal += 1
        if n_with_prefix >= 8 and n_with_internal <= 2:
            return cand
    return None


def _collect_special_strings(hf_tok: Any, vocab: Dict[str, int]) -> Set[str]:
    specials: Set[str] = set()
    for attr in ("all_special_tokens", "additional_special_tokens"):
        val = getattr(hf_tok, attr, None)
        if isinstance(val, (list, tuple, set)):
            for s in val:
                if isinstance(s, str):
                    specials.add(s)
    added_dec = getattr(hf_tok, "added_tokens_decoder", None)
    if isinstance(added_dec, dict):
        for tok_obj in added_dec.values():
            content = getattr(tok_obj, "content", tok_obj)
            if isinstance(content, str):
                specials.add(content)
    for s in vocab:
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("<") and s.endswith(">")):
            specials.add(s)
    return specials


def is_supported(hf_tok: Any) -> bool:
    try:
        vocab = hf_tok.get_vocab()
    except Exception:
        return False
    if not isinstance(vocab, dict) or len(vocab) < 100:
        return False
    if auto_detect_sp_prefix(vocab) is not None:
        return False
    cfg = _read_tok_cfg(hf_tok)
    if cfg is not None:
        m = cfg.get("model") or {}
        if m.get("type") != "BPE":
            return False
        if not (m.get("merges") or []):
            return False
        if m.get("fuse_unk") is True or m.get("continuing_subword_prefix") or m.get("end_of_word_suffix"):
            return False
    try:
        out = hf_tok("ACGT", add_special_tokens=False)
        ids = out["input_ids"] if "input_ids" in out else out
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if not isinstance(ids, list) or len(ids) == 0:
            return False
    except Exception:
        return False
    return True


class CachedLMMBPE:
    """Opt-in cached bounded-horizon lookahead BPE encoder."""

    DEFAULT_CACHE_DIR_ENV = "DNATOK_LMM_CACHE_DIR"

    def __init__(
        self,
        hf_tok: Any,
        *,
        K: Optional[int] = None,
        safety: Optional[int] = None,
        sp_prefix: Optional[str] = None,
        cache_path: Optional[str] = None,
        n_guard_min: Optional[int] = None,
        max_cache_entries: int = 500_000,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self.hf_tok = hf_tok
        self.log = log or logging.getLogger("dnatok_lmm_bpe")
        if not is_supported(hf_tok):
            raise ValueError(
                "CachedLMMBPE: tokenizer not supported (requires non-SP BPE with merges)"
            )
        vocab = hf_tok.get_vocab()
        self._vocab = vocab
        self._cfg = _read_tok_cfg(hf_tok)
        self._id_to_str = {v: k for k, v in vocab.items()}
        self._specials = _collect_special_strings(hf_tok, vocab)
        max_id = max(vocab.values()) + 1

        non_special_lens = [len(s) for s in vocab if s not in self._specials]
        max_tok_len = max(non_special_lens) if non_special_lens else 16
        if safety is None:
            safety = max_tok_len
        if K is None:
            K = 2 * max_tok_len + 2
        if K <= safety:
            raise ValueError(f"K={K} must be > safety={safety}")
        self.K = int(K)
        self.safety = int(safety)
        self.sp_prefix = sp_prefix or auto_detect_sp_prefix(vocab)
        self.n_guard_min = (
            int(n_guard_min)
            if n_guard_min is not None
            else _infer_n_guard_min(self._cfg, default_min=8)
        )
        self.max_cache_entries = int(max_cache_entries)
        self._lock = threading.RLock()

        self.tok_clen = np.ones(max_id, dtype=np.int32)
        for s, idx in vocab.items():
            if s in self._specials:
                self.tok_clen[idx] = 1
            elif self.sp_prefix and s.startswith(self.sp_prefix):
                self.tok_clen[idx] = max(1, len(s) - len(self.sp_prefix))
            else:
                self.tok_clen[idx] = max(1, len(s))

        self.cache: Dict[str, Tuple[Tuple[int, ...], int]] = {}
        self.final_cache: Dict[str, Tuple[int, ...]] = {}
        self.n_run_cache: Dict[str, Tuple[int, ...]] = {}

        self.n_hits = 0
        self.n_misses = 0
        self.n_hf_calls = 0
        self.n_run_calls = 0

        self._cache_path = cache_path
        if cache_path and Path(cache_path).exists():
            try:
                self.load(cache_path)
                self.log.info(
                    "CachedLMMBPE: loaded %d main + %d final + %d n_run entries from %s",
                    len(self.cache), len(self.final_cache), len(self.n_run_cache), cache_path,
                )
            except ValueError as e:
                self.log.warning("CachedLMMBPE: cache load failed (%s); starting fresh", e)

    def _safe_emit(self, ids: List[int]) -> Tuple[Tuple[int, ...], int]:
        if not ids:
            return (), 1
        threshold = self.K - self.safety
        cp = 0
        eu = 0
        for j, tid in enumerate(ids):
            tl = int(self.tok_clen[tid]) if 0 <= tid < len(self.tok_clen) else 1
            if tl <= 0:
                tl = 1
            new = cp + tl
            if new <= threshold:
                cp = new
                eu = j + 1
            else:
                break
        if eu == 0:
            eu = 1
            tid0 = ids[0]
            tl = int(self.tok_clen[tid0]) if 0 <= tid0 < len(self.tok_clen) else 1
            cp = max(1, tl)
        return tuple(ids[:eu]), cp

    def _encode_n_run(self, text: str) -> List[int]:
        with self._lock:
            e = self.n_run_cache.get(text)
        if e is None:
            ids = self.hf_tok(text, add_special_tokens=False)["input_ids"]
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            e = tuple(int(x) for x in ids)
            with self._lock:
                if len(self.n_run_cache) < self.max_cache_entries:
                    self.n_run_cache[text] = e
                self.n_run_calls += 1
        return list(e)

    def _encode_signal(self, text: str) -> List[int]:
        K = self.K
        n = len(text)
        out: List[int] = []
        i = 0
        while i < n:
            rem = n - i
            if rem <= K:
                s = text[i:i + rem]
                with self._lock:
                    e = self.final_cache.get(s)
                    if e is not None:
                        self.n_hits += 1
                if e is None:
                    ids = self.hf_tok(s, add_special_tokens=False)["input_ids"]
                    if hasattr(ids, "tolist"):
                        ids = ids.tolist()
                    e = tuple(int(x) for x in ids)
                    with self._lock:
                        if len(self.final_cache) < self.max_cache_entries:
                            self.final_cache[s] = e
                        self.n_misses += 1
                        self.n_hf_calls += 1
                out.extend(e)
                break
            s = text[i:i + K]
            with self._lock:
                e_main = self.cache.get(s)
                if e_main is not None:
                    self.n_hits += 1
            if e_main is None:
                ids = self.hf_tok(s, add_special_tokens=False)["input_ids"]
                if hasattr(ids, "tolist"):
                    ids = ids.tolist()
                em, adv = self._safe_emit([int(x) for x in ids])
                e_main = (em, adv)
                with self._lock:
                    if len(self.cache) < self.max_cache_entries:
                        self.cache[s] = e_main
                    self.n_misses += 1
                    self.n_hf_calls += 1
            em, adv = e_main
            out.extend(em)
            i += max(1, adv)
        return out

    def encode_one(self, seq: str) -> List[int]:
        if not seq:
            return []
        parts = _split_on_n_runs(seq, min_n=self.n_guard_min)
        out: List[int] = []
        for kind, text in parts:
            if kind == "N_run":
                out.extend(self._encode_n_run(text))
            else:
                out.extend(self._encode_signal(text))
        return out

    def encode_batch(self, seqs: List[str]) -> List[List[int]]:
        return [self.encode_one(s) for s in seqs]

    def warm_up(self, corpus_seqs: List[str]) -> None:
        for s in corpus_seqs:
            _ = self.encode_one(s)

    def save(self, path: str) -> Tuple[int, int]:
        with self._lock:
            return _save_cache_file(
                path,
                cache=self.cache,
                final_cache=self.final_cache,
                n_run_cache=self.n_run_cache,
                K=self.K,
                safety=self.safety,
                vocab=self._vocab,
                cfg=self._cfg,
                sp_prefix=self.sp_prefix,
            )

    def load(self, path: str) -> None:
        cache, final_cache, n_run_cache, K, safety, sp_prefix = _load_cache_file(
            path, self._vocab, self._cfg
        )
        if K != self.K or safety != self.safety:
            raise ValueError(
                f"cache K/safety ({K}, {safety}) doesn't match current ({self.K}, {self.safety})"
            )
        if (sp_prefix or "") != (self.sp_prefix or ""):
            raise ValueError(
                f"cache sp_prefix ({sp_prefix!r}) doesn't match current ({self.sp_prefix!r})"
            )
        with self._lock:
            self.cache.update(cache)
            self.final_cache.update(final_cache)
            self.n_run_cache.update(n_run_cache)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cache_size": len(self.cache),
                "final_cache_size": len(self.final_cache),
                "n_run_cache_size": len(self.n_run_cache),
                "n_hits": self.n_hits,
                "n_misses": self.n_misses,
                "n_hf_calls": self.n_hf_calls,
                "n_run_calls": self.n_run_calls,
                "K": self.K,
                "safety": self.safety,
                "n_guard_min": self.n_guard_min,
                "sp_prefix": self.sp_prefix,
            }

    def reset_stats(self) -> None:
        with self._lock:
            self.n_hits = 0
            self.n_misses = 0
            self.n_hf_calls = 0
            self.n_run_calls = 0
