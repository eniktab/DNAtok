#!/usr/bin/env python3
"""Extract figure-data CSVs from per-rerun summary.json + results.json files.

Produces one CSV per main-text panel (see make_figures_v3.py).
GPU utilization is derived as fwd_s / total_s (the only honest single-stream
proxy when nvidia-smi sampling was not enabled on a given run).

Inputs   : results_local/{h200_consolidated, gpu_busy_h200, a100_consolidated,
                          h200_v1_stack, gb10_p05_n3_*}
Outputs  : results_local/figure_data/*.csv
"""
from __future__ import annotations
import csv
import json
import re
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "results_local" / "figure_data"


def load(p):
    with open(p) as f: return json.load(f)


def write(name, rows):
    path = OUT / name
    if not rows:
        print(f"  [skip] {name}: no rows"); return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"  wrote {name}  ({len(rows)} rows)")


SHORT = {
    "zhihan1996/DNABERT-2-117M":                                  "DNABERT-2",
    "AIRI-Institute/gena-lm-bert-base-t2t":                       "GENA-LM",
    "metagene-ai/METAGENE-1":                                     "METAGENE-1",
    "InstaDeepAI/NTv3_8M_pre":                                    "NTv3",
    "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species":   "NTv2",
    "LongSafari/hyenadna-tiny-1k-seqlen-hf":                      "HyenaDNA",
    "arcinstitute/evo2_1b_base":                                  "Evo2-1B",
}


def _short(m): return SHORT.get(m, m.split("/")[-1])


# ---------------------------------------------------------------------
# Pipeline 05 — Fig 1d (H200) + Fig 5a (cross-platform)
# ---------------------------------------------------------------------

def _p05(path, platform):
    d, rows = load(path), []
    for s in d["summary"]:
        hf = max((r for r in s["results"] if r["label"].startswith("hf")),
                 key=lambda r: r["bp_per_s"])
        dn = max((r for r in s["results"] if r["label"].startswith("dnatok")),
                 key=lambda r: r["bp_per_s"])
        rows.append({
            "platform":          platform,
            "configuration":     _short(s["model_id"]),
            "model_id":          s["model_id"],
            "window_bp":         s["window_bp"],
            "hf_mbp_per_s":      round(hf["bp_per_s"] / 1e6, 2),
            "hf_label":          hf["label"],
            "dnatok_mbp_per_s":  round(dn["bp_per_s"] / 1e6, 2),
            "dnatok_variant":    dn["label"],
            "speedup":           round(dn["bp_per_s"] / max(hf["bp_per_s"], 1e-9), 3),
            "bit_identical":     s.get("bit_identical"),
            "source_file":       str(path),
        })
    return rows


def fig1d_and_fig5a():
    sources = []
    for sub in ["h200_consolidated/05_pretokenize/20260521-122241/summary.json",
                "h200_consolidated/05_pretokenize/20260521-145153/summary.json",
                "h200_consolidated/p05_n3/05_pretokenize/20260521-153121/summary.json"]:
        p = ROOT / "results_local" / sub
        if p.exists(): sources.append((p, "H200"))
    a = ROOT / "results_local/a100_consolidated/pretokenize/20260521-164547/summary.json"
    if a.exists(): sources.append((a, "A100"))
    for d in sorted((ROOT / "results_local").glob("gb10_p05_n3_*")):
        for f in d.rglob("summary.json"):
            sources.append((f, "GB10")); break

    all_rows = []
    for p, lab in sources: all_rows.extend(_p05(p, lab))

    fig1d = [r for r in all_rows
             if r["source_file"].endswith("20260521-153121/summary.json")]
    write("figure1_panel_d_pretok.csv", fig1d)

    by = {}
    for r in all_rows: by.setdefault((r["platform"], r["configuration"]), []).append(r)
    fig5a = []
    for (plat, cfg), runs in sorted(by.items()):
        fig5a.append({
            "configuration":     cfg,
            "platform":          plat,
            "n_runs":            len(runs),
            "speedup":           round(statistics.median(r["speedup"] for r in runs), 3),
            "hf_mbp_per_s":      round(statistics.median(r["hf_mbp_per_s"] for r in runs), 2),
            "dnatok_mbp_per_s":  round(statistics.median(r["dnatok_mbp_per_s"] for r in runs), 2),
            "dnatok_variant":    runs[0]["dnatok_variant"],
        })
    write("figure5_panel_a_platforms.csv", fig5a)


# ---------------------------------------------------------------------
# Sustained throughput (Pipeline 04 / bio_examples) → Fig 1b/c, 2a-e, 4
# Schema: pipelines = [{label, tok_s, fwd_s, total_s, total_tokens}, ...]
# GPU util proxy: util = fwd_s / total_s   (single-stream, no overlap)
# ---------------------------------------------------------------------

def _gpu_util(p):
    return min(1.0, p["fwd_s"] / max(p["total_s"], 1e-9))


def _entries(d):
    """Return per-engine entries from a results.json regardless of schema."""
    if "results" in d: return d["results"]
    if "pipelines" in d: return d["pipelines"]
    return []


def _util(e):
    """Real nvidia-smi util_mean if present else fwd/total proxy (single-stream)."""
    g = e.get("gpu", {})
    if g and "util_mean" in g: return g["util_mean"]
    return min(100.0, 100.0 * e.get("fwd_s", 0) / max(e.get("total_s", 1e-9), 1e-9))


def _best(engines, prefer_mode="sequential"):
    """Lowest total_s, preferring `sequential` mode when both exist."""
    if not engines: return None
    seq = [e for e in engines if e.get("mode", "sequential") == prefer_mode]
    pool = seq if seq else engines
    return min(pool, key=lambda x: x.get("total_s", float("inf")))


def sustained_panels():
    # (results.json,  family,  case_study_id)
    # Gadi gpuhopper H200 sustained-throughput results are the canonical
    # production data; local-host runs are used only when Gadi files are
    # unavailable.
    cells = [
        ("gadi_sustained/ntv3_max_gadi.json", "NTv3-8M",    "ntv3"),
        ("gadi_sustained/hyena_gadi.json",    "HyenaDNA",   "hyenadna"),
        ("gadi_sustained/dnabert2_gadi.json", "DNABERT-2",  "dnabert2"),
        ("gadi_sustained/gena_lm_gadi.json",  "GENA-LM",    "gena_lm"),
        ("gadi_sustained/ntv2_gadi.json",     "NTv2-50M",   "ntv2"),
        ("gadi_sustained/metagene_gadi.json", "METAGENE-1", "metagene"),
        ("gadi_sustained/evo2_1b_gadi.json",  "Evo2-1B",    "evo2_1b"),
        ("h200_consolidated/06_evo2_7b/win8192/20260521-150247/results.json",
         "Evo2-7B",    "evo2_7b"),
    ]

    fig2, fig1b, fig1c, fig2e = [], [], [], []

    for sub, family, case in cells:
        p = ROOT / "results_local" / sub
        if not p.exists():
            print(f"  [miss] {sub}"); continue
        d = load(p)
        entries = _entries(d)
        hf = [x for x in entries if x.get("label", "").startswith("hf")]
        dn = [x for x in entries if x.get("label", "").startswith("dnatok")]
        if not hf or not dn:
            print(f"  [skip cell] {family}: no hf/dnatok entries")
            continue
        hf_best = _best(hf); dn_best = _best(dn)
        if not (hf_best and dn_best): continue

        spd  = hf_best["total_s"] / max(dn_best["total_s"], 1e-9)
        u_hf = _util(hf_best); u_dn = _util(dn_best)
        win  = d.get("window_bp", "")
        title = f"{family} @ {win}bp" if win else family

        fig2.append({
            "configuration":   title,
            "case_study":      case,
            "tok_s_hf":        round(hf_best["tok_s"], 3),
            "fwd_s_hf":        round(hf_best["fwd_s"], 3),
            "total_s_hf":      round(hf_best["total_s"], 3),
            "gpu_util_hf":     round(u_hf, 1),
            "tok_s_dnatok":    round(dn_best["tok_s"], 3),
            "fwd_s_dnatok":    round(dn_best["fwd_s"], 3),
            "total_s_dnatok":  round(dn_best["total_s"], 3),
            "gpu_util_dnatok": round(u_dn, 1),
            "speedup_total":   round(spd, 2),
            "speedup_tok":     round(hf_best["tok_s"] / max(dn_best["tok_s"], 1e-9), 1),
        })

        fig1b.append({
            "family":           family,
            "gpu_util_hf":      round(u_hf, 1),
            "gpu_util_dnatok":  round(u_dn, 1),
        })

        fig1c.append({
            "configuration":  title,
            "family":         family,
            "speedup":        round(spd, 2),
            "gpu_util_gain":  round(u_dn - u_hf, 1),
            "window_bp":      win,
        })

        fig2e.append({
            "configuration":         title,
            "speedup":               round(spd, 2),
            "dnatok_gpu_util_mean":  round(u_dn, 1),
        })

    write("figure2_panel_a_through_d.csv", fig2)
    write("figure1_panel_b_gpu_util.csv", fig1b)
    write("figure1_panel_c_bubble.csv", fig1c)
    write("figure2_panel_e_envelope.csv", fig2e)


def biology_panels():
    """Fig 4 — End-to-end biological case studies from bio_examples."""
    cases = [
        ("h200_consolidated/02_ntv3/20260521-143021/results.json",
         "NTv3-8M chr21 4kbp",      "ntv3"),
        ("h200_consolidated/03_dnabert2/20260521-143254/results.json",
         "DNABERT-2 ENCODE CTCF",   "dnabert2"),
        ("gpu_busy_h200/BIO01_evo2_clinvar_retry/20260521-134955/results.json",
         "Evo2-1B ClinVar SNVs",    "evo2_clinvar"),
        ("h200_consolidated/06_evo2_7b/win8192/20260521-150247/results.json",
         "Evo2-7B chr19 8kbp",      "evo2_7b"),
    ]
    out = []
    for sub, title, case in cases:
        p = ROOT / "results_local" / sub
        if not p.exists():
            print(f"  [bio miss] {sub}"); continue
        d = load(p)
        entries = _entries(d)
        hf = [x for x in entries if x.get("label","").startswith("hf")]
        dn = [x for x in entries if x.get("label","").startswith("dnatok")]
        if not (hf and dn): continue
        hf_best = _best(hf); dn_best = _best(dn)
        u_hf = _util(hf_best); u_dn = _util(dn_best)
        spd = hf_best["total_s"] / max(dn_best["total_s"], 1e-9)
        out.append({
            "case_study":         case,
            "configuration":      title,
            "tok_time_hf_s":      round(hf_best["tok_s"], 3),
            "fwd_time_hf_s":      round(hf_best["fwd_s"], 3),
            "total_time_hf_s":    round(hf_best["total_s"], 3),
            "tok_time_dnatok_s":  round(dn_best["tok_s"], 3),
            "fwd_time_dnatok_s":  round(dn_best["fwd_s"], 3),
            "total_time_dnatok_s":round(dn_best["total_s"], 3),
            "tok_speedup":        round(hf_best["tok_s"] / max(dn_best["tok_s"], 1e-9), 1),
            "e2e_speedup":        round(spd, 2),
            "gpu_util_hf":        round(u_hf, 1),
            "gpu_util_dnatok":    round(u_dn, 1),
        })
    write("figure4_panels.csv", out)


# ---------------------------------------------------------------------
# Cache warm-up (RR_WARMUP) → Fig 3d
# Cache breadth-focus (RR_BREADTH) → Fig 3e
# ---------------------------------------------------------------------

def cache_panels():
    p = ROOT / "results_local/gpu_busy_h200/RR_WARMUP/warmup_sweep.json"
    if p.exists():
        d = load(p)
        rows = []
        for e in d["cells"]:
            rows.append({
                "model":            _short(e["model"]),
                "warmup_mbp":       e["warmup_mbp"],
                "throughput_mbp_per_s": round(e["throughput_mbp_per_s"], 2),
                "speedup":          round(e["speedup"], 2),
                "identity_rate":    round(e["identity_rate"], 4),
                "cache_size":       e["cache_size_at_end"],
            })
        write("figure3_panel_d_warmup.csv", rows)

    p = ROOT / "results_local/gpu_busy_h200/RR_BREADTH/breadth_focus.json"
    if p.exists():
        d = load(p)
        rows = []
        for e in d["cells"]:
            rows.append({
                "model":                  _short(e["model"]),
                "warmup_policy":          e["policy"],
                "warmup_chrom":           e["warmup_chrom"],
                "held_out_chrom":         e["held_out_chrom"],
                "speedup_warmup_chrom":   round(e["speedup_warmup_chrom"], 2),
                "speedup_held_out_chrom": round(e["speedup_held_out_chrom"], 2),
                "identity_warmup":        round(e["identity_warmup"], 4),
                "identity_held_out":      round(e["identity_held_out"], 4),
                "cache_size":             e["cache_size_at_end"],
            })
        write("figure3_panel_e_breadth.csv", rows)


# ---------------------------------------------------------------------
# V1 systems-layer ablation (RR6) → Fig 5b
# ---------------------------------------------------------------------

def v1_ablation():
    """Fig 5b — H1 dispatch falsification (speculative vs single).

    Source: results_local/gadi_v1_ablation/v1_ablation_a100.csv
    Columns: label,model,scenario,chunk,n_reads,p25_ms,p50_ms,p75_ms,mean_ms,...
    """
    p = ROOT / "results_local/gadi_v1_ablation/v1_ablation_a100.csv"
    if not p.exists():
        print("  [v1] no V1 ablation CSV — figure5_panel_b skipped"); return
    rows_raw = list(csv.DictReader(p.open()))
    # Group by (model, scenario) → speculative vs single
    keyed = {}
    for r in rows_raw:
        keyed.setdefault((r["model"], r["scenario"]), {})[r["label"]] = float(r["p50_ms"])
    out = []
    for (model, scen), labs in sorted(keyed.items()):
        spec = labs.get("speculative"); sing = labs.get("single")
        if not (spec and sing): continue
        out.append({
            "model":            model,
            "scenario":         scen,
            "speculative_p50_ms": round(spec, 1),
            "single_p50_ms":     round(sing, 1),
            "speedup":          round(sing / spec, 3),
        })
    write("figure5_panel_b_v1_ablation.csv", out)


# ---------------------------------------------------------------------
# 56-cell identity matrix (RR4a) → Fig 3b
# ---------------------------------------------------------------------

def identity_matrix():
    p = ROOT / "results_local/gpu_busy_h200/RR4a_bpe_identity_56cell.log"
    rows = []
    if p.exists():
        current_model = None
        for line in p.read_text().splitlines():
            m = re.match(r"^([A-Za-z0-9_/.-]+):\s*$", line.strip())
            if m and "/" in m.group(1):
                current_model = _short(m.group(1)); continue
            m = re.match(
                r"^\s*✓\s+(chr\w+)_(\d+)bp:\s+match=([0-9.]+)%\s+speedup=([0-9.]+)×",
                line)
            if m and current_model:
                rows.append({
                    "model":          current_model,
                    "chromosome":     m.group(1),
                    "window_bp":      int(m.group(2)),
                    "identity_rate":  float(m.group(3)) / 100.0,
                    "speedup":        float(m.group(4)),
                })
    write("figure3_panel_b_identity_matrix.csv", rows)


# ---------------------------------------------------------------------
# K-sweep (RR7) → Fig 5c
# ---------------------------------------------------------------------

def k_sweep():
    p = ROOT / "results_local/gpu_busy_h200/RR7_K_sweep.json"
    if not p.exists():
        for alt in (ROOT / "results_local/gpu_busy_h200").glob("RR7_K_sweep*.json"):
            p = alt; break
    rows = []
    if p.exists():
        d = load(p)
        for e in d.get("cells", d if isinstance(d, list) else []):
            rows.append({
                "model":     _short(e.get("model", "")),
                "k_value":   e.get("k") or e.get("K"),
                "speedup":   round(e.get("speedup", 0), 2),
                "identity":  round(e.get("identity_rate", 0), 4),
                "cache_size":e.get("cache_size_at_end"),
            })
    write("figure5_panel_c_k_sweep.csv", rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[extract] writing CSVs to {OUT}")
    fig1d_and_fig5a()
    sustained_panels()
    biology_panels()
    cache_panels()
    v1_ablation()
    identity_matrix()
    k_sweep()
    print(f"[extract] done")


if __name__ == "__main__":
    sys.exit(main())
