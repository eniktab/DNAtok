#!/usr/bin/env python3
"""Portable cgroup-aware head-to-head benchmark of 2026 external BPE tokenizers
(gigatoken 0.11.x, fastokens 0.3.x, tiktoken 0.11+/0.14+, Hugging Face Rust)
on real GRCh38 chr21 genomic sequences across all 8 genomic BPE models and the
11-point (B, L) length-scaling grid (150 bp to 32,768 bp).

Gadi-safe: zero deletion calls, create-only scratch files, respects PBS cgroup
CPU core affinity (`os.sched_getaffinity(0)`), and resolves model snapshots via
`benchmarks.model_registry.resolve_model_path`.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bio_examples"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import subprocess
import numpy as np
from tokenizers import Tokenizer as HFTokenizer
import tiktoken


def _safe_child_import_ok(code_snippet: str) -> bool:
    try:
        r = subprocess.run([sys.executable, "-c", code_snippet], capture_output=True, timeout=30)
        return r.returncode == 0
    except Exception:
        return False


gt = None
if _safe_child_import_ok("import gigatoken"):
    try:
        import gigatoken as gt
    except Exception:
        gt = None

fastokens = None
if _safe_child_import_ok("import fastokens"):
    try:
        import fastokens
    except Exception:
        fastokens = None

from benchmarks.model_registry import resolve_model_path
from benchmarks.run_genome_biology_v2_suite import _load_fasta_str, get_spec

BPE_MODELS = [
    ("DNABERT2_117M",    "zhihan1996/DNABERT-2-117M"),
    ("DNABERT_S",        "zhihan1996/DNABERT-S"),
    ("GROVER",           "PoetschLab/GROVER"),
    ("GENA_LM_BERT_t2t", "AIRI-Institute/gena-lm-bert-base-t2t"),
    ("GenomeOcean_100M", "DOEJGI/GenomeOcean-100M"),
    ("Mistral_DNA_138M", "RaphaelMourad/Mistral-DNA-v1-138M-hg38"),
    ("Omni_DNA_116M",    "zehui127/Omni-DNA-116M"),
    ("METAGENE_1",       "metagene-ai/METAGENE-1"),
]


def load_chr21_euchromatic() -> str:
    full = _load_fasta_str("chr21").upper()
    clean = "".join(ch for ch in full[10_000_000:] if ch in "ACGT")
    if len(clean) < 30_000_000:
        raise RuntimeError(f"Unexpectedly short clean chr21: {len(clean)}")
    return clean


def slice_disjoint_rep_windows(clean_chr21: str, win_bp: int, n_seqs: int, rep_idx: int, n_reps: int = 5) -> List[str]:
    region_len = len(clean_chr21) // max(1, n_reps)
    base = (rep_idx % max(1, n_reps)) * region_len
    avail = region_len - win_bp
    stride = max(17, avail // max(1, n_seqs + 2))
    out = [clean_chr21[base + i * stride : base + i * stride + win_bp] for i in range(n_seqs)]
    assert len(set(out)) >= int(0.95 * n_seqs) or win_bp <= 32, f"Too many duplicates in rep {rep_idx}: {len(set(out))}/{n_seqs}"
    return out


def pad_lists_numpy(id_lists: List[List[int]], pad_id: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    b = len(id_lists)
    lens = [len(x) for x in id_lists]
    max_l = max(lens) if lens else 0
    ids = np.full((b, max_l), pad_id, dtype=np.int64)
    msk = np.zeros((b, max_l), dtype=np.int64)
    for i, row in enumerate(id_lists):
        l = len(row)
        if l:
            ids[i, :l] = row
            msk[i, :l] = 1
    return ids, msk


def summarize(vals: List[float]) -> Dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 2),
        "sd": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
        "median": round(statistics.median(vals), 2),
    }


def build_adapted_dnabert2_files(tjson_path: Path, scratch_dir: Path):
    d = json.loads(tjson_path.read_text(encoding="utf-8"))
    vocab = dict(d["model"]["vocab"])
    merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in d["model"]["merges"]]

    vocab_gt = dict(vocab)
    nxt = max(vocab_gt.values()) + 1
    for b in range(256):
        hx = f"<0x{b:02X}>"
        s1 = chr(b) if 32 <= b < 127 else None
        if s1 and s1 in vocab_gt:
            continue
        if hx not in vocab_gt:
            vocab_gt[hx] = nxt
            nxt += 1
    d_gt = dict(d)
    d_gt["model"] = dict(d["model"], vocab=vocab_gt, byte_fallback=True)
    d_gt["pre_tokenizer"] = None
    scratch_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    gt_path = scratch_dir / f"dnabert2_gt_{stamp}.json"
    gt_path.write_text(json.dumps(d_gt), encoding="utf-8")

    ranks: Dict[bytes, int] = {}
    for b in range(256):
        ch = bytes([b])
        s = chr(b)
        if b < 128 and s in vocab:
            ranks[ch] = vocab[s]
    for a, b in merges:
        ranks[(a + b).encode("utf-8")] = vocab[a + b]
    used = set(ranks.values())
    free_ids = [i for i in range(max(used) + 256) if i not in used]
    fi = 0
    for b in range(256):
        ch = bytes([b])
        if ch not in ranks:
            ranks[ch] = free_ids[fi]
            fi += 1
    tt_path = scratch_dir / f"dnabert2_tt_{stamp}.tiktoken"
    tt_lines = [f"{base64.b64encode(k).decode()} {r}" for k, r in sorted(ranks.items(), key=lambda x: x[1])]
    tt_path.write_text("\n".join(tt_lines) + "\n", encoding="utf-8")
    pat = r"[A-Za-z0-9_]+|[^\w\s]+"
    tt_adapted = tiktoken.Encoding(name="dnabert2_exact", pat_str=pat, mergeable_ranks=ranks, special_tokens={})
    return str(gt_path), str(tt_path), pat, tt_adapted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.out_json}")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    avail_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 8))
    n_pin8 = min(8, len(avail_cpus))
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(avail_cpus[:n_pin8]))
    os.environ["RAYON_NUM_THREADS"] = str(n_pin8)

    clean_chr21 = load_chr21_euchromatic()
    scratch_dir = Path(os.environ.get("DNATOK_TEST_SCRATCH") or os.environ.get("TMPDIR") or str(args.out_json.parent))

    results: Dict[str, Any] = {
        "meta": {
            "hostname": platform.node(),
            "cpu_arch": platform.machine(),
            "allocated_cpus": len(avail_cpus),
            "pinned_8t_cpus": n_pin8,
            "gigatoken_available": gt is not None,
            "fastokens_available": fastokens is not None,
            "tiktoken_version": getattr(tiktoken, "__version__", "unknown"),
        },
        "native_tokenizer_json_compatibility": [],
        "adapted_dnabert2_grid_8c": [],
    }

    print("=== [1/2] Out-of-the-Box Genomic tokenizer.json Compatibility Across All 8 BPE Models ===", flush=True)
    for spec_name, repo in BPE_MODELS:
        snap = resolve_model_path(get_spec(spec_name))
        if snap is None:
            raise FileNotFoundError(f"Missing snapshot for {spec_name}")
        tjson = Path(snap) / "tokenizer.json"
        rec: Dict[str, Any] = {"spec": spec_name, "repo": repo}
        if gt is not None:
            try:
                _ = gt.Tokenizer(str(tjson))
                rec["gigatoken_native"] = {"supported": True}
            except Exception as e:
                rec["gigatoken_native"] = {"supported": False, "error": str(e).splitlines()[0]}
        else:
            rec["gigatoken_native"] = {"supported": None, "error": "package not installed"}
        if fastokens is not None:
            try:
                _ = fastokens.Tokenizer.from_file(str(tjson))
                rec["fastokens_native"] = {"supported": True}
            except Exception as e:
                rec["fastokens_native"] = {"supported": False, "error": str(e).splitlines()[0]}
        else:
            rec["fastokens_native"] = {"supported": None, "error": "package not installed"}
        print(f"  {spec_name:18s} | gigatoken={rec['gigatoken_native']['supported']} | fastokens={rec['fastokens_native']['supported']}", flush=True)
        results["native_tokenizer_json_compatibility"].append(rec)

    print("\n=== [2/2] Disjoint-Region Head-to-Head Benchmark on Adapted 100%-Exact DNABERT-2 ===", flush=True)
    snap_db = Path(resolve_model_path(get_spec("DNABERT2_117M")))
    tjson_db = snap_db / "tokenizer.json"
    hf_db = HFTokenizer.from_file(str(tjson_db))
    gt_json_path, tt_file_path, pat, tt_ad = build_adapted_dnabert2_files(tjson_db, scratch_dir)

    check_seqs = slice_disjoint_rep_windows(clean_chr21, 1024, 128, 0, args.replicates)
    ref128 = [e.ids for e in hf_db.encode_batch(check_seqs, add_special_tokens=False)]
    assert tt_ad.encode_ordinary_batch(check_seqs, num_threads=n_pin8) == ref128
    if gt is not None:
        assert gt.Tokenizer(gt_json_path).encode_batch_list(check_seqs, parallel=True) == ref128
    if fastokens is not None:
        assert [list(e.ids) for e in fastokens.Tokenizer.from_tiktoken(tt_file_path, pattern=pat).encode_batch(check_seqs, add_special_tokens=False)] == ref128
    print("  [EXACTNESS OK] 128/128 chr21 windows bit-identical across active Rust peers!", flush=True)

    bpe_grid = [
        (512, 150), (64, 150), (16, 1024), (32, 1024), (64, 1024),
        (256, 1024), (512, 512), (8, 4096), (4, 8192), (1, 16384), (1, 32768),
    ]
    for B, L in bpe_grid:
        loops = max(6, min(40, int(1_048_576 // max(1, B * L)) * 4))
        n_tot = B * loops
        mbp = (n_tot * L) / 1e6

        gt_raw, gt_pad, ft_raw, ft_pad, tt_raw, tt_pad = [], [], [], [], [], []
        for rep in range(args.replicates):
            pool = slice_disjoint_rep_windows(clean_chr21, L, n_tot, rep, args.replicates)
            batches = [pool[k * B : (k + 1) * B] for k in range(loops)]

            if gt is not None:
                gt_f1 = gt.Tokenizer(gt_json_path)
                _ = gt_f1.encode_batch(["ACGTACGT"], parallel=True)
                t0 = time.perf_counter()
                for b_seqs in batches:
                    _ = gt_f1.encode_batch(b_seqs, parallel=True)
                gt_raw.append(mbp / (time.perf_counter() - t0))

                gt_f2 = gt.Tokenizer(gt_json_path)
                _ = gt_f2.encode_batch_padded(["ACGTACGT"], pad_id=3, parallel=True)
                t0 = time.perf_counter()
                for b_seqs in batches:
                    arr_u32, lens_i64 = gt_f2.encode_batch_padded(b_seqs, pad_id=3, parallel=True)
                    ids_i64 = arr_u32.astype(np.int64)
                    _ = (np.arange(ids_i64.shape[1])[None, :] < lens_i64[:, None]).astype(np.int64)
                gt_pad.append(mbp / (time.perf_counter() - t0))

            if fastokens is not None:
                ft_f1 = fastokens.Tokenizer.from_tiktoken(tt_file_path, pattern=pat)
                _ = ft_f1.encode_batch(["ACGTACGT"], add_special_tokens=False)
                t0 = time.perf_counter()
                for b_seqs in batches:
                    _ = ft_f1.encode_batch(b_seqs, add_special_tokens=False)
                ft_raw.append(mbp / (time.perf_counter() - t0))

                ft_f2 = fastokens.Tokenizer.from_tiktoken(tt_file_path, pattern=pat)
                ft_f2.enable_padding(pad_id=3, pad_token="[PAD]")
                _ = ft_f2.encode_batch(["ACGTACGT"], add_special_tokens=False)
                t0 = time.perf_counter()
                for b_seqs in batches:
                    enc = ft_f2.encode_batch(b_seqs, add_special_tokens=False)
                    ids_i64 = np.asarray([e.ids for e in enc], dtype=np.int64)
                    _ = (ids_i64 != 3).astype(np.int64)
                ft_pad.append(mbp / (time.perf_counter() - t0))

            t0 = time.perf_counter()
            for b_seqs in batches:
                _ = tt_ad.encode_ordinary_batch(b_seqs, num_threads=n_pin8)
            tt_raw.append(mbp / (time.perf_counter() - t0))

            t0 = time.perf_counter()
            for b_seqs in batches:
                rows = tt_ad.encode_ordinary_batch(b_seqs, num_threads=n_pin8)
                _ = pad_lists_numpy(rows)
            tt_pad.append(mbp / (time.perf_counter() - t0))

        row: Dict[str, Any] = {
            "B": B,
            "L": L,
            "gigatoken_8t_raw_mbps": summarize(gt_raw) if gt_raw else None,
            "gigatoken_8t_rust_padded_mbps": summarize(gt_pad) if gt_pad else None,
            "fastokens_8t_raw_mbps": summarize(ft_raw) if ft_raw else None,
            "fastokens_8t_padded_mbps": summarize(ft_pad) if ft_pad else None,
            "tiktoken_8t_raw_mbps": summarize(tt_raw),
            "tiktoken_8t_padded_mbps": summarize(tt_pad),
        }
        print(
            f"  ({B:4d} x {L:5d}) | gigatoken_pad={row['gigatoken_8t_rust_padded_mbps']['mean'] if gt_pad else 'N/A'} | "
            f"fastokens_pad={row['fastokens_8t_padded_mbps']['mean'] if ft_pad else 'N/A'} | "
            f"tiktoken_pad={row['tiktoken_8t_padded_mbps']['mean']:6.2f} Mbp/s",
            flush=True,
        )
        results["adapted_dnabert2_grid_8c"].append(row)

    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[COMPETITORS DONE] Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
