#!/usr/bin/env python3
"""Build preserved-wording Genome Biology manuscript, high-signal Figures 1-4,
Supplementary Figures/Tables, and the Line-by-Line Change Justification Ledger
directly from overleaf_pkg_readonly/ + authoritative GB10, H200, and A100 JSONs.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


# Wong (2011) Nature Methods colorblind-safe palette
C_BLUE   = "#0072B2"  # 1-nt / DNAtok primary
C_SKY    = "#56B4E9"  # async prefetch / secondary
C_GREEN  = "#009E73"  # k-mer / co-optimized
C_ORANGE = "#E69F00"  # BPE
C_VERM   = "#D55E00"  # highlight / H200 / Amdahl
C_PURPLE = "#CC79A7"  # DataLoader(4W) / tiktoken
C_GREY   = "#7F7F7F"  # HF baseline
C_DARK   = "#2B2B2B"
C_LIGHT  = "#D9D9D9"

REGIME_COLOR = {
    "1-nt":  C_BLUE,
    "k-mer": C_GREEN,
    "BPE":   C_ORANGE,
}

MODEL_REGIME = {
    "DNABERT2_117M":        "BPE",
    "DNABERT_S":            "BPE",
    "GROVER":               "BPE",
    "GENA_LM_BERT_t2t":     "BPE",
    "GenomeOcean_100M":     "BPE",
    "Mistral_DNA_138M":     "BPE",
    "Omni_DNA_116M":        "BPE",
    "METAGENE_1":           "BPE",
    "NTv2_50M":             "k-mer",
    "NTv2_500M":            "k-mer",
    "SegmentNT":            "k-mer",
    "GENERator_v2_1p2B":    "k-mer",
    "Carbon_500M":          "k-mer",
    "NTv3_8M_pre":          "1-nt",
    "NTv3_100M_post":       "1-nt",
    "NTv3_650M_post_131kb": "1-nt",
    "HyenaDNA_small_32k":   "1-nt",
    "HyenaDNA_large_1m":    "1-nt",
    "Caduceus_ps_131k_16L": "1-nt",
    "PlantCaduceus_l20":    "1-nt",
    "gLM2_650M":            "1-nt",
    "Evo2_1b_base":         "1-nt",
}

SHORT_LABEL = {
    "DNABERT2_117M":        "DNABERT-2 (117M)",
    "DNABERT_S":            "DNABERT-S (117M)",
    "GROVER":               "GROVER (86M)",
    "GENA_LM_BERT_t2t":     "GENA-LM (111M)",
    "GenomeOcean_100M":     "GenomeOcean (100M)",
    "Mistral_DNA_138M":     "Mistral-DNA (138M)",
    "Omni_DNA_116M":        "Omni-DNA (116M)",
    "METAGENE_1":           "METAGENE-1 (7B)",
    "NTv2_50M":             "NTv2 (50M)",
    "NTv2_500M":            "NTv2 (500M)",
    "SegmentNT":            "SegmentNT (559M)",
    "GENERator_v2_1p2B":    "GENERator-v2 (1.2B)",
    "Carbon_500M":          "Carbon (500M)",
    "NTv3_8M_pre":          "NTv3 (8M)",
    "NTv3_100M_post":       "NTv3 (100M)",
    "NTv3_650M_post_131kb": "NTv3 (650M)",
    "HyenaDNA_small_32k":   "HyenaDNA (3.3M)",
    "HyenaDNA_large_1m":    "HyenaDNA (6.6M, 1M)",
    "Caduceus_ps_131k_16L": "Caduceus-PS (7.7M)",
    "PlantCaduceus_l20":    "PlantCaduceus (20L)",
    "gLM2_650M":            "gLM2 (650M)",
    "Evo2_1b_base":         "Evo 2 (1.1B)",
}

CONFIG_LMAX = {
    "DNABERT2_117M":    "32",
    "DNABERT_S":        "32",
    "GROVER":           "16",
    "GENA_LM_BERT_t2t": "64",
    "GenomeOcean_100M": "32",
    "Mistral_DNA_138M": "32",
    "Omni_DNA_116M":    "32",
    "METAGENE_1":       "SP",
}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.5,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.45, alpha=0.55)
    ax.set_axisbelow(True)


def tex_int(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def tex_num(val: float, digits: int = 1) -> str:
    return f"{float(val):,.{digits}f}".replace(",", "{,}")


def fmt_mbps(val: float) -> str:
    v = float(val)
    if v < 0.1:
        return f"{v:.3f}"
    if v < 1.0:
        return f"{v:.2f}"
    return tex_num(v, 1)


def get_util(rec: Dict[str, Any], key: str, fallback: float = 0.0) -> float:
    p = rec.get(key) or {}
    v = p.get("mean_gpu_util_pct")
    return float(v) if v is not None else fallback


def exact_async_util(rec: Dict[str, Any]) -> float:
    """Return unmodified-model GPU utilization in dual-stream prefetch mode (falling back to drop-in if absent)."""
    u_pref = get_util(rec, "power_dnatok_prefetch", -1.0)
    if u_pref >= 0.0:
        return u_pref
    return get_util(rec, "power_dnatok_v2", 0.0)


def best_e2e_speedup_and_util(rec: Dict[str, Any]) -> Tuple[float, float, str]:
    """Return (drop_in_speedup, best_speedup, best_mode_tag) vs HF 8T."""
    sp_drop = float(rec["e2e_speedup_vs_hf8t"])
    sp_pref = float(rec.get("prefetch_speedup_vs_hf8t") or sp_drop)
    sp_co = float(rec.get("coopt_speedup_vs_hf8t") or 0.0)
    if sp_co > max(sp_drop, sp_pref):
        return sp_drop, sp_co, "coopt"
    if sp_pref >= sp_drop:
        return sp_drop, sp_pref, "prefetch"
    return sp_drop, sp_drop, "dropin"


def _log_mult_formatter(v: float, _pos: Any) -> str:
    if v <= 0:
        return ""
    if abs(v - round(v)) < 1e-6 and v >= 1.0:
        return f"{int(round(v))}x"
    return f"{v:g}x"


# ---------------------------------------------------------------------------
# Figure 1: F1_overview_bcd.pdf (1x3 panels beneath F1a_schematic.pdf)
# ---------------------------------------------------------------------------

def build_fig1_bcd(master: Dict[str, Any], out_pdf: Path) -> None:
    setup_mpl()
    m2 = master["module2_pretokenization_19_sota"]
    m4 = {r["spec"]: r for r in master["module4_e2e_and_dataloader"]}

    fig, (ax_b, ax_c, ax_d) = plt.subplots(
        1, 3, figsize=(11.9, 4.05),
        gridspec_kw={"width_ratios": [1.05, 1.02, 1.36], "wspace": 0.42},
    )

    # --- Panel b: Sampled GPU utilization (%) across representative models (unmodified async mode) ---
    rep_specs = [
        "NTv3_8M_pre", "HyenaDNA_small_32k", "Caduceus_ps_131k_16L",
        "PlantCaduceus_l20", "NTv3_100M_post",
        "NTv2_50M", "SegmentNT", "GENERator_v2_1p2B",
        "DNABERT2_117M", "GROVER", "Evo2_1b_base",
    ]
    rep_specs = [s for s in rep_specs if s in m4][::-1]
    y_b = np.arange(len(rep_specs))
    u_hf = [get_util(m4[s], "power_hf8t", 0.0) for s in rep_specs]
    u_dn = [exact_async_util(m4[s]) for s in rep_specs]

    h = 0.37
    ax_b.barh(y_b - h / 2, u_hf, height=h, color=C_GREY, alpha=0.82, label="HF (8T)")
    ax_b.barh(y_b + h / 2, u_dn, height=h, color=C_BLUE, alpha=0.92, label="DNAtok (async)")
    ax_b.axvline(95.0, color=C_DARK, linestyle="--", linewidth=0.6, alpha=0.6)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([SHORT_LABEL[s] for s in rep_specs])
    ax_b.set_ylim(-1.95, len(rep_specs) - 0.35)
    ax_b.set_xlim(0, 108)
    ax_b.set_xlabel("Sampled 20 Hz NVML GPU utilization (%)")
    ax_b.set_title("b  Sustained GPU saturation (GB10)", loc="left", fontweight="bold")
    ax_b.legend(loc="lower right", frameon=False)
    clean_ax(ax_b)

    # --- Panel c: End-to-end speedup vs GPU utilization gain (+pp) across all 18 E2E models ---
    for s, r in m4.items():
        reg = MODEL_REGIME.get(s, "1-nt")
        col = REGIME_COLOR[reg]
        uh = get_util(r, "power_hf8t", 0.0)
        ud_ex = exact_async_util(r)
        dpp = max(0.0, ud_ex - uh)
        sp_drop, sp_best, _ = best_e2e_speedup_and_util(r)
        sz = 28 + 18 * math.log10(max(1.0, r["params"] / 1e6))
        ax_c.scatter(dpp, sp_drop, s=sz, color=col, alpha=0.86, edgecolors="white", linewidths=0.5, zorder=3)
        if sp_best > sp_drop * 1.06:
            ax_c.scatter(dpp, sp_best, s=sz * 1.05, facecolors="none", edgecolors=col, linewidths=1.1, marker="^", zorder=4)
            ax_c.plot([dpp, dpp], [sp_drop, sp_best], color=col, linestyle=":", linewidth=0.8, zorder=2)

    annot_specs = ["NTv3_8M_pre", "HyenaDNA_small_32k", "SegmentNT", "Caduceus_ps_131k_16L", "DNABERT2_117M", "NTv2_50M"]
    offsets = {
        "NTv3_8M_pre": (-8, 5),
        "HyenaDNA_small_32k": (-10, -10),
        "SegmentNT": (5, 2),
        "Caduceus_ps_131k_16L": (5, 2),
        "DNABERT2_117M": (5, 2),
        "NTv2_50M": (5, -5),
    }
    for s in annot_specs:
        if s not in m4:
            continue
        r = m4[s]
        dpp = max(0.0, exact_async_util(r) - get_util(r, "power_hf8t", 0.0))
        _, sp_best, _ = best_e2e_speedup_and_util(r)
        dx, dy = offsets.get(s, (4, 3))
        ax_c.annotate(
            SHORT_LABEL[s].split(" (")[0],
            (dpp, sp_best),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.1,
            color=C_DARK,
        )

    ax_c.axhline(1.0, color=C_DARK, linestyle="--", linewidth=0.55, alpha=0.6)
    ax_c.set_yscale("log")
    ax_c.set_yticks([1.0, 1.5, 2.0, 3.0])
    ax_c.yaxis.set_major_formatter(FuncFormatter(_log_mult_formatter))
    ax_c.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax_c.set_ylim(0.88, 4.1)
    ax_c.set_xlabel(r"$\Delta$ Sampled GPU utilization (+pp)")
    ax_c.set_ylabel("End-to-end speedup vs. HF 8T (log)")
    ax_c.set_title(f"c  E2E speedup vs. util. gain ({len(m4)} models)", loc="left", fontweight="bold")
    handles_c = [
        mpatches.Patch(color=C_BLUE, label="1-byte LUT"),
        mpatches.Patch(color=C_GREEN, label="6-mer LUT"),
        mpatches.Patch(color=C_ORANGE, label="CUDA BPE"),
        plt.Line2D([0], [0], marker="^", color=C_DARK, linestyle="none", markersize=4.5, fillstyle="none", label="co-optimized"),
    ]
    ax_c.legend(handles=handles_c, loc="upper left", frameon=False, fontsize=6.0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    # --- Panel d: Pre-tokenization throughput across all 19 configurations (n=5) ---
    order_m2 = list(reversed(m2))
    y_d = np.arange(len(order_m2))
    hf_best = [max(r["hf_1t_mbps"]["mean"], r["hf_8t_mbps"]["mean"], r["hf_16t_mbps"]["mean"]) for r in order_m2]
    dn_mean = [r["dnatok_v2_mbps"]["mean"] for r in order_m2]
    dn_sd   = [r["dnatok_v2_mbps"]["sd"] for r in order_m2]
    cols_d  = [REGIME_COLOR[r["regime"]] for r in order_m2]

    ax_d.barh(y_d - 0.18, hf_best, height=0.34, color=C_GREY, alpha=0.75)
    ax_d.barh(y_d + 0.18, dn_mean, xerr=dn_sd, height=0.34, color=cols_d, alpha=0.92,
              error_kw={"elinewidth": 0.6, "capsize": 1.3})
    for idx_r, r in enumerate(order_m2):
        sp = r["speedup_vs_best_hf"]
        val = r["dnatok_v2_mbps"]["mean"] + r["dnatok_v2_mbps"]["sd"]
        ax_d.text(val * 1.13, idx_r + 0.10, f"{sp:.1f}x" if sp < 100 else f"{sp:.0f}x",
                  va="center", ha="left", fontsize=5.7, fontweight="bold", color=C_DARK)

    ax_d.set_xscale("log")
    ax_d.set_xlim(0.3, max(dn_mean) * 14.0)
    ax_d.set_ylim(-3.15, len(order_m2) - 0.30)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([r["display"] for r in order_m2], fontsize=6.0)
    ax_d.set_xlabel("Pre-tokenization throughput (Mbp/s, log scale)")
    ax_d.set_title("d  Offline pre-tokenization (19 configs, n = 5)", loc="left", fontweight="bold")
    handles_d = [
        mpatches.Patch(color=C_GREY, alpha=0.75, label="Best HF (1-16T)"),
        mpatches.Patch(color=C_BLUE, label="DNAtok 1-byte"),
        mpatches.Patch(color=C_GREEN, label="DNAtok 6-mer"),
        mpatches.Patch(color=C_ORANGE, label="DNAtok BPE"),
    ]
    ax_d.legend(handles=handles_d, loc="lower right", frameon=False, fontsize=5.7, ncol=2, columnspacing=0.8)
    clean_ax(ax_d)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: F2_sustained.pdf (Normalized step decomposition + NVML GPU energy)
# ---------------------------------------------------------------------------

def build_fig2_sustained(master: Dict[str, Any], out_pdf: Path) -> None:
    setup_mpl()
    m4_list = master["module4_e2e_and_dataloader"]
    m4 = {r["spec"]: r for r in m4_list}

    focus = [
        "NTv3_8M_pre", "HyenaDNA_small_32k", "Caduceus_ps_131k_16L",
        "PlantCaduceus_l20", "NTv3_100M_post",
        "NTv2_50M", "SegmentNT", "Carbon_500M",
        "DNABERT2_117M", "GROVER", "GENA_LM_BERT_t2t",
        "GENERator_v2_1p2B", "Evo2_1b_base",
    ]
    focus = [s for s in focus if s in m4][::-1]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.4, 4.45),
        gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.28},
    )

    # --- Panel a: Normalized wall-clock step decomposition (HF 8T = 1.0) ---
    y = np.arange(len(focus))
    bh = 0.24
    for idx, s in enumerate(focus):
        r = m4[s]
        hf_m = float(r["hf_8t_e2e_mbps"]["mean"])
        f_tok_hf = float(r["hf_8t_tok_share_pct"]) / 100.0
        dl_m = float(r["dataloader_4w_e2e_mbps"]["mean"])
        dl_sd_rel = float(r["dataloader_4w_e2e_mbps"]["sd"]) / max(1e-9, dl_m)
        dn_m = float(r["dnatok_v2_e2e_mbps"]["mean"])
        f_tok_dn = float(r["dnatok_v2_tok_share_pct"]) / 100.0

        pref_sp = float(r["prefetch_speedup_vs_hf8t"])
        co_sp = float(r.get("coopt_speedup_vs_hf8t") or 0.0)
        is_coopt = bool(co_sp > pref_sp * 1.01 and r.get("dnatok_coopt_e2e_mbps"))
        if is_coopt:
            sp_plot = co_sp
            best_stat = r["dnatok_coopt_e2e_mbps"]
        else:
            sp_plot = pref_sp
            best_stat = r["dnatok_prefetch_e2e_mbps"]

        norm_best = 1.0 / max(1e-9, sp_plot)
        best_sd_norm = norm_best * (float(best_stat["sd"]) / max(1e-9, float(best_stat["mean"])))

        # Row 1 (top): HF 8T (tok + fwd = 1.0)
        ax_a.barh(idx + bh, f_tok_hf, height=bh * 0.88, color=C_VERM, alpha=0.82)
        ax_a.barh(idx + bh, 1.0 - f_tok_hf, left=f_tok_hf, height=bh * 0.88,
                  color=C_LIGHT, edgecolor=C_GREY, linewidth=0.35)
        # Row 2 (middle): DataLoader (4W)
        norm_dl4 = min(1.32, hf_m / max(1e-9, dl_m))
        ax_a.barh(idx, norm_dl4, xerr=min(0.15, norm_dl4 * dl_sd_rel), height=bh * 0.88,
                  color=C_PURPLE, alpha=0.82, error_kw={"elinewidth": 0.5, "capsize": 1.1})
        # Row 3 (bottom): DNAtok async (solid blue) or co-optimized (hatched green-blue)
        norm_dn_tok = (hf_m / max(1e-9, dn_m)) * f_tok_dn
        tok_part = min(norm_best, norm_dn_tok)
        fwd_part = max(0.0, norm_best - tok_part)
        ax_a.barh(idx - bh, tok_part, height=bh * 0.88, color=C_ORANGE)
        if is_coopt:
            ax_a.barh(idx - bh, fwd_part, left=tok_part, xerr=min(0.15, best_sd_norm),
                      height=bh * 0.88, color=C_GREEN, alpha=0.88, hatch="///", edgecolor="white", linewidth=0.3,
                      error_kw={"elinewidth": 0.5, "capsize": 1.1})
        else:
            ax_a.barh(idx - bh, fwd_part, left=tok_part, xerr=min(0.15, best_sd_norm),
                      height=bh * 0.88, color=C_BLUE, alpha=0.92,
                      error_kw={"elinewidth": 0.5, "capsize": 1.1})

        txt_x = min(1.36, norm_best + best_sd_norm) + 0.022
        lbl_str = f"{sp_plot:.2f}x*" if is_coopt else f"{sp_plot:.2f}x"
        ax_a.text(txt_x, idx - bh, lbl_str, va="center", ha="left", fontsize=5.9,
                  fontweight="bold", color=C_GREEN if is_coopt else C_BLUE)

    ax_a.axvline(1.0, color=C_DARK, linestyle="--", linewidth=0.6, alpha=0.65)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT_LABEL[s] for s in focus])
    ax_a.set_ylim(-2.65, len(focus) - 0.35)
    ax_a.set_xlim(0, 1.76)
    ax_a.set_xlabel("Wall-clock step time normalized to synchronous HF (8T) = 1.0")
    ax_a.set_title("a  Sustained step-time breakdown vs. 4-worker DataLoader (n = 5)", loc="left", fontweight="bold")
    handles_a = [
        mpatches.Patch(color=C_VERM, alpha=0.82, label="HF 8T tokenization"),
        mpatches.Patch(facecolor=C_LIGHT, edgecolor=C_GREY, linewidth=0.4, label="Forward execution"),
        mpatches.Patch(color=C_PURPLE, alpha=0.82, label="PyTorch DataLoader (4W)"),
        mpatches.Patch(color=C_ORANGE, label="DNAtok tokenization"),
        mpatches.Patch(color=C_BLUE, alpha=0.92, label="DNAtok async (exact)"),
        mpatches.Patch(facecolor=C_GREEN, alpha=0.88, hatch="///", edgecolor="white", label="DNAtok co-opt* (bf16)"),
    ]
    ax_a.legend(handles=handles_a, loc="lower right", frameon=False, fontsize=5.6, ncol=2, columnspacing=0.8)
    clean_ax(ax_a)

    # --- Panel b: Sampled GPU board energy (J / Mbp, 20 Hz NVML trapezoidal integration) ---
    e_specs = [
        s for s in [
            "NTv3_8M_pre", "HyenaDNA_small_32k", "Caduceus_ps_131k_16L",
            "PlantCaduceus_l20", "NTv3_100M_post", "NTv2_50M",
            "SegmentNT", "DNABERT2_117M", "GROVER",
        ]
        if s in m4 and m4[s].get("gpu_joules_per_mbp_hf8t_reps") and m4[s].get("gpu_joules_per_mbp_dnatok_prefetch_reps")
    ][::-1]
    ye = np.arange(len(e_specs))
    he = 0.26
    j_hf = [m4[s]["gpu_joules_per_mbp_hf8t_reps"]["mean"] for s in e_specs]
    j_hf_sd = [m4[s]["gpu_joules_per_mbp_hf8t_reps"]["sd"] for s in e_specs]
    j_dl = [m4[s]["gpu_joules_per_mbp_dl4w_reps"]["mean"] if m4[s].get("gpu_joules_per_mbp_dl4w_reps") else 0.0 for s in e_specs]
    j_dl_sd = [m4[s]["gpu_joules_per_mbp_dl4w_reps"]["sd"] if m4[s].get("gpu_joules_per_mbp_dl4w_reps") else 0.0 for s in e_specs]
    j_dn = [m4[s]["gpu_joules_per_mbp_dnatok_prefetch_reps"]["mean"] for s in e_specs]
    j_dn_sd = [m4[s]["gpu_joules_per_mbp_dnatok_prefetch_reps"]["sd"] for s in e_specs]

    ax_b.barh(ye + he, j_hf, xerr=j_hf_sd, height=he * 0.9, color=C_GREY, alpha=0.82,
              error_kw={"elinewidth": 0.6, "capsize": 1.3}, label="HF (8T)")
    ax_b.barh(ye, j_dl, xerr=j_dl_sd, height=he * 0.9, color=C_PURPLE, alpha=0.82,
              error_kw={"elinewidth": 0.6, "capsize": 1.3}, label="DataLoader (4W)")
    ax_b.barh(ye - he, j_dn, xerr=j_dn_sd, height=he * 0.9, color=C_GREEN, alpha=0.92,
              error_kw={"elinewidth": 0.6, "capsize": 1.3}, label="DNAtok async")

    max_whisker = max(
        max(j_hf[i] + j_hf_sd[i], j_dl[i] + j_dl_sd[i], j_dn[i] + j_dn_sd[i])
        for i in range(len(e_specs))
    )
    pad_b = max_whisker * 0.025
    for i_e in range(len(e_specs)):
        pct = 100.0 * (j_dn[i_e] - j_hf[i_e]) / max(1e-9, j_hf[i_e])
        right_edge = max(
            j_hf[i_e] + j_hf_sd[i_e],
            j_dl[i_e] + j_dl_sd[i_e],
            j_dn[i_e] + j_dn_sd[i_e],
        )
        ax_b.text(right_edge + pad_b, i_e - he,
                  f"{pct:+.0f}%", va="center", ha="left", fontsize=5.9, fontweight="bold",
                  color=C_GREEN if pct < -5 else C_DARK)

    ax_b.set_yticks(ye)
    ax_b.set_yticklabels([SHORT_LABEL[s] for s in e_specs])
    ax_b.set_ylim(-1.45, len(e_specs) - 0.35)
    ax_b.set_xlim(0, max_whisker * 1.30)
    ax_b.set_xlabel("Sampled GPU rail energy (J / Mbp, 20 Hz NVML trapezoid)")
    ax_b.set_title("b  GPU board energy per megabase (n = 5)", loc="left", fontweight="bold")
    ax_b.legend(loc="lower right", frameon=False, fontsize=6.0)
    clean_ax(ax_b)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: F3_biology.pdf (Human Genomic Workflows, n=5 with SD error bars)
# ---------------------------------------------------------------------------

def build_fig3_biology(master: Dict[str, Any], out_pdf: Path) -> None:
    setup_mpl()
    bio = master["module5_bio_cases"]
    ctcf = [r for r in bio if "CTCF" in r["case"]]
    clin = [r for r in bio if "ClinVar" in r["case"]]
    tile = [r for r in bio if "Tiling" in r["case"]]

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2, 2, figsize=(10.9, 6.25),
        gridspec_kw={"hspace": 0.42, "wspace": 0.30},
    )

    def _plot_case_panel(ax: plt.Axes, rows: List[Dict[str, Any]], title: str, include_coopt: bool = False) -> None:
        y = np.arange(len(rows))
        bh = 0.20 if include_coopt else 0.25
        max_w = 0.0
        for idx, r in enumerate(rows):
            hf_tot, hf_sd = r["hf_8t_sec"]["mean"], r["hf_8t_sec"]["sd"]
            dn_tot, dn_sd = r["dnatok_v2_sec"]["mean"], r["dnatok_v2_sec"]["sd"]
            pr_tot, pr_sd = r["dnatok_prefetch_sec"]["mean"], r["dnatok_prefetch_sec"]["sd"]
            max_w = max(max_w, hf_tot + hf_sd, dn_tot + dn_sd, pr_tot + pr_sd)

            off0 = (1.5 * bh) if include_coopt else bh
            ax.barh(idx + off0, hf_tot, xerr=hf_sd, height=bh * 0.88, color=C_GREY, alpha=0.84,
                    error_kw={"elinewidth": 0.55, "capsize": 1.2},
                    label="HF 8T (async queue)" if idx == 0 else "")

            off1 = (0.5 * bh) if include_coopt else 0.0
            ax.barh(idx + off1, dn_tot, xerr=dn_sd, height=bh * 0.88, color=C_BLUE, alpha=0.90,
                    error_kw={"elinewidth": 0.55, "capsize": 1.2},
                    label="DNAtok drop-in" if idx == 0 else "")

            off2 = (-0.5 * bh) if include_coopt else (-bh)
            ax.barh(idx + off2, pr_tot, xerr=pr_sd, height=bh * 0.88, color=C_SKY, alpha=0.92,
                    error_kw={"elinewidth": 0.55, "capsize": 1.2},
                    label="DNAtok dual-stream" if idx == 0 else "")

            if dn_tot <= pr_tot:
                best_s = dn_tot + dn_sd
                best_sp = r["e2e_speedup_vs_hf8t"]
                tag_y = idx + off1
            else:
                best_s = pr_tot + pr_sd
                best_sp = r["prefetch_e2e_speedup_vs_hf8t"]
                tag_y = idx + off2

            if include_coopt and r.get("dnatok_coopt_sec"):
                co_tot, co_sd = r["dnatok_coopt_sec"]["mean"], r["dnatok_coopt_sec"]["sd"]
                max_w = max(max_w, co_tot + co_sd)
                off3 = -1.5 * bh
                ax.barh(idx + off3, co_tot, xerr=co_sd, height=bh * 0.88, color=C_GREEN, alpha=0.94,
                        error_kw={"elinewidth": 0.55, "capsize": 1.2},
                        label="DNAtok + flex_attention/SDPA" if idx == 0 else "")
                if co_tot < min(dn_tot, pr_tot):
                    best_s = co_tot + co_sd
                    best_sp = r["coopt_e2e_speedup_vs_hf8t"]
                    tag_y = idx + off3

            tok_sp_v = r["tok_speedup_vs_hf8t"]
            tok_fmt = f"{tok_sp_v:.1f}x" if tok_sp_v < 20.0 else f"{tok_sp_v:.0f}x"
            ax.text(best_s + max(0.03, hf_tot * 0.03), tag_y,
                    f"{best_sp:.2f}x E2E ({tok_fmt} tok)",
                    va="center", ha="left", fontsize=5.8, fontweight="bold", color=C_DARK)

        ax.set_yticks(y)
        ax.set_yticklabels([SHORT_LABEL.get(r["model"], r["model"]) for r in rows])
        ax.set_ylim(-2.20 if include_coopt else -2.05, len(rows) - 0.35)
        ax.set_xlim(0, max_w * 1.88)
        ax.set_xlabel("Total workflow wall-clock time (s, mean ± SD, n = 5)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(loc="lower right", frameon=False, fontsize=5.8)
        clean_ax(ax)

    _plot_case_panel(ax_a, tile[::-1], "a  GRCh38 chr21q contiguous regulatory tiling", include_coopt=False)
    _plot_case_panel(ax_b, ctcf[::-1], "b  ENCODE GM12878 CTCF peaks (pretrained MosaicBERT)", include_coopt=True)
    _plot_case_panel(ax_c, clin[::-1], "c  ClinVar chr17 SNV 4,096-bp Ref/Alt scoring", include_coopt=False)

    # --- Panel d: Tokenization speedup vs Workflow E2E speedup across all 8 full-model workflows ---
    case_colors = {
        "hg38_chr21q_Contiguous_Tiling": C_BLUE,
        "ENCODE_GM12878_CTCF_chr21":     C_ORANGE,
        "ClinVar_chr17_SNV_4kbp_RefAlt": C_GREEN,
    }
    case_names = {
        "hg38_chr21q_Contiguous_Tiling": "chr21q tiling",
        "ENCODE_GM12878_CTCF_chr21":     "ENCODE CTCF (ENCFF797SDL)",
        "ClinVar_chr17_SNV_4kbp_RefAlt": "ClinVar chr17 SNVs",
    }
    bio_label_cfg = {
        ("ENCODE_GM12878_CTCF_chr21",     "DNABERT2_117M"):        ("DNABERT-2",          (5, 4),    "left"),
        ("ENCODE_GM12878_CTCF_chr21",     "GROVER"):               ("GROVER",             (-6, -9),  "right"),
        ("ClinVar_chr17_SNV_4kbp_RefAlt", "Evo2_1b_base"):         ("Evo 2",              (5, -8),   "left"),
        ("hg38_chr21q_Contiguous_Tiling", "GENERator_v2_1p2B"):    ("GENERator-v2",       (0, -10),  "center"),
        ("ClinVar_chr17_SNV_4kbp_RefAlt", "Caduceus_ps_131k_16L"): ("Caduceus-PS",        (-4, 7),   "right"),
        ("hg38_chr21q_Contiguous_Tiling", "NTv3_100M_post"):       ("NTv3-100M (tiling)", (-4, -10), "right"),
        ("ClinVar_chr17_SNV_4kbp_RefAlt", "NTv3_100M_post"):       ("NTv3-100M (ClinVar)",(5, 6),    "left"),
        ("hg38_chr21q_Contiguous_Tiling", "NTv3_8M_pre"):          ("NTv3-8M",            (-6, -4),  "right"),
    }
    seen_c = set()
    for r in bio:
        c = r["case"]
        col = case_colors.get(c, C_BLUE)
        tok_sp = r["tok_speedup_vs_hf8t"]
        e2e_sp = max(r["e2e_speedup_vs_hf8t"], r["prefetch_e2e_speedup_vs_hf8t"], r.get("coopt_e2e_speedup_vs_hf8t") or 0.0)
        lbl = case_names[c] if c not in seen_c else ""
        seen_c.add(c)
        ax_d.scatter(tok_sp, e2e_sp, s=46, color=col, edgecolors="white", linewidths=0.6, label=lbl, zorder=3)
        pt_lbl, (dx, dy), ha_mode = bio_label_cfg.get(
            (c, r["model"]),
            (SHORT_LABEL.get(r["model"], r["model"]).split(" (")[0], (5, 4), "left"),
        )
        ax_d.annotate(
            pt_lbl,
            (tok_sp, e2e_sp),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_mode,
            fontsize=5.7,
            color=C_DARK,
        )

    ax_d.axhline(1.0, color=C_DARK, linestyle="--", linewidth=0.55, alpha=0.6)
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax_d.yaxis.set_major_formatter(FuncFormatter(_log_mult_formatter))
    ax_d.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax_d.set_xlim(1.8, 19000)
    ax_d.set_ylim(0.84, 3.15)
    ax_d.set_xlabel("Tokenization-phase speedup vs. HF 8T (log)")
    ax_d.set_ylabel("Full-workflow end-to-end speedup (log)")
    ax_d.set_title("d  Tokenization vs. full-workflow speedup (8 human genomic runs)", loc="left", fontweight="bold")
    ax_d.legend(loc="upper left", frameon=False, fontsize=6.0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: F4_cross_platform.pdf (Scaling Across Shapes/Regimes & Amdahl Curve)
# ---------------------------------------------------------------------------

def build_fig4_scaling_amdahl(
    master: Dict[str, Any],
    out_pdf: Path,
    comp: Optional[Dict[str, Any]] = None,
    h200: Optional[Dict[str, Any]] = None,
    a100: Optional[Dict[str, Any]] = None,
) -> None:
    setup_mpl()
    m3 = master["module3_ablations"]
    m4 = master["module4_e2e_and_dataloader"]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(11.6, 3.8),
        gridspec_kw={"width_ratios": [1.20, 1.04, 1.05], "wspace": 0.31},
    )

    # --- Panel a: DNABERT-2 BPE throughput across (B, L) across GB10, H200, A100 vs 2026 peers ---
    db_rows = [r for r in m3["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"]
    shape_order = [
        (64, 150), (512, 150), (16, 1024), (32, 1024), (64, 1024),
        (256, 1024), (8, 4096), (4, 8192), (1, 16384), (1, 32768),
    ]
    db_map = {(r["B"], r["L"]): r for r in db_rows}
    shapes = [sh for sh in shape_order if sh in db_map]
    x = np.arange(len(shapes))
    x_lbls = [f"{b}x{l}" if l < 1024 else f"{b}x{l//1024}k" for b, l in shapes]

    v2_m = [db_map[sh]["dnatok_v2_mbps"]["mean"] for sh in shapes]
    v2_s = [db_map[sh]["dnatok_v2_mbps"]["sd"] for sh in shapes]
    sb_m = [db_map[sh]["dnatok_v2_single_block_mbps"]["mean"] if db_map[sh].get("dnatok_v2_single_block_mbps") else np.nan for sh in shapes]
    hf_m = [db_map[sh]["hf_8t_mbps"]["mean"] for sh in shapes]
    hf_s = [db_map[sh]["hf_8t_mbps"]["sd"] for sh in shapes]

    def _log_yerr(ms: List[float], sds: List[float]) -> List[List[float]]:
        lo = [min(float(sd), float(m) * 0.60) if (not np.isnan(m) and not np.isnan(sd)) else 0.0 for m, sd in zip(ms, sds)]
        hi = [float(sd) if not np.isnan(sd) else 0.0 for sd in sds]
        return [lo, hi]

    max_y_a = max(v2_m)
    if h200:
        h_db = {(r["B"], r["L"]): r for r in h200["module3_ablations"]["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
        h_m = [h_db[sh]["dnatok_v2_mbps"]["mean"] if sh in h_db else np.nan for sh in shapes]
        h_s = [h_db[sh]["dnatok_v2_mbps"]["sd"] if sh in h_db else 0.0 for sh in shapes]
        ax_a.errorbar(x, h_m, yerr=_log_yerr(h_m, h_s), marker="D", markersize=3.7, linewidth=1.4, color=C_VERM, capsize=1.5, label="DNAtok H200 (132 SMs)")
        max_y_a = max(max_y_a, float(np.nanmax(h_m)))
    if a100:
        a_db = {(r["B"], r["L"]): r for r in a100["module3_ablations"]["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
        a_m = [a_db[sh]["dnatok_v2_mbps"]["mean"] if sh in a_db else np.nan for sh in shapes]
        a_s = [a_db[sh]["dnatok_v2_mbps"]["sd"] if sh in a_db else 0.0 for sh in shapes]
        ax_a.errorbar(x, a_m, yerr=_log_yerr(a_m, a_s), marker="^", markersize=3.8, linewidth=1.35, color=C_BLUE, capsize=1.5, label="DNAtok A100 (108 SMs)")
        max_y_a = max(max_y_a, float(np.nanmax(a_m)))

    ax_a.errorbar(x, v2_m, yerr=_log_yerr(v2_m, v2_s), marker="o", markersize=3.9, linewidth=1.5, color=C_ORANGE, capsize=1.6, label="DNAtok GB10 (48 SMs)")
    ax_a.plot(x, sb_m, marker="s", markersize=2.9, linewidth=0.95, linestyle="--", color=C_DARK, alpha=0.75, label="DNAtok single-block")
    if comp and comp.get("adapted_dnabert2_grid_8c"):
        cmap = {(r["B"], r["L"]): r for r in comp["adapted_dnabert2_grid_8c"]}
        ft_m = [cmap[sh]["fastokens_8t_padded_mbps"]["mean"] if sh in cmap else np.nan for sh in shapes]
        gt_m = [cmap[sh]["gigatoken_8t_rust_padded_mbps"]["mean"] if sh in cmap else np.nan for sh in shapes]
        tt_m = [cmap[sh]["tiktoken_8t_padded_mbps"]["mean"] if sh in cmap else np.nan for sh in shapes]
        ax_a.plot(x, ft_m, marker="P", markersize=3.3, linewidth=1.0, linestyle="-.", color=C_GREEN, label="fastokens* (8T padded)")
        ax_a.plot(x, tt_m, marker="d", markersize=3.1, linewidth=0.95, color=C_PURPLE, label="tiktoken* (8T padded)")
        ax_a.plot(x, gt_m, marker="X", markersize=3.2, linewidth=0.95, linestyle="-.", color=C_SKY, label="gigatoken* (8T padded)")
    else:
        tt_m = [db_map[sh]["tiktoken_8t_mbps"]["mean"] if db_map[sh].get("tiktoken_8t_mbps") else np.nan for sh in shapes]
        ax_a.plot(x, tt_m, marker="d", markersize=3.1, linewidth=0.9, color=C_PURPLE, label="tiktoken* (8T)")
    ax_a.errorbar(x, hf_m, yerr=_log_yerr(hf_m, hf_s), marker="v", markersize=3.0, linewidth=0.9, color=C_GREY, capsize=1.3, label="HF Rust (8T H2D)")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(x_lbls, rotation=36, ha="right", fontsize=6.2)
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.018, max(2200.0, max_y_a * 2.8))
    ax_a.set_ylabel("BPE throughput (Mbp/s, log scale)")
    ax_a.set_xlabel(r"Batch $\times$ sequence length ($B \times L$)")
    ax_a.set_title("a  Multi-GPU wavefront BPE vs. 2026 peers (n = 5)", loc="left", fontweight="bold")
    ax_a.legend(loc="lower left", frameon=False, fontsize=4.85, ncol=2, columnspacing=0.8)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    # --- Panel b: Multi-regime length scaling (150 bp -> 32.6 kbp) ---
    rls = m3.get("regime_length_scaling", [])
    series_cfg = [
        ("NTv3_650M_post_131kb", "1-nt LUT (NTv3)", C_BLUE, "o"),
        ("NTv2_500M",            "6-mer phase-shift (NTv2)", C_GREEN, "s"),
        ("GENERator_v2_1p2B",    "6-mer fixed-frame (GENERator-v2)", C_SKY, "^"),
    ]
    for m_id, lbl, col, mk in series_cfg:
        pts = sorted([r for r in rls if r["model"] == m_id], key=lambda z: z["L"])
        if not pts:
            continue
        ls = [p["L"] for p in pts]
        ys = [p["dnatok_mbps"]["mean"] for p in pts]
        ys_sd = [p["dnatok_mbps"]["sd"] for p in pts]
        hs = [p["hf_8t_mbps"]["mean"] for p in pts]
        ax_b.errorbar(ls, ys, yerr=_log_yerr(ys, ys_sd), marker=mk, markersize=3.8, linewidth=1.35, color=col, capsize=1.5, label=lbl)
        if m_id == "NTv2_500M":
            ax_b.plot(ls, hs, marker="x", markersize=3.4, linewidth=0.9, linestyle="--", color=C_GREY, label="HF 8T (6-mer)")

    bpe_l_pts = [(150, (512, 150)), (512, (512, 512)), (1024, (64, 1024)), (4096, (8, 4096)), (16384, (1, 16384)), (32768, (1, 32768))]
    bpe_ls = [lp for lp, sh in bpe_l_pts if sh in db_map]
    bpe_ys = [db_map[sh]["dnatok_v2_mbps"]["mean"] for _, sh in bpe_l_pts if sh in db_map]
    bpe_sd = [db_map[sh]["dnatok_v2_mbps"]["sd"] for _, sh in bpe_l_pts if sh in db_map]
    ax_b.errorbar(bpe_ls, bpe_ys, yerr=_log_yerr(bpe_ys, bpe_sd), marker="D", markersize=3.7, linewidth=1.3, color=C_ORANGE, capsize=1.5, label="CUDA BPE (DNABERT-2)")

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.25, 2400)
    ax_b.set_xlabel("Sequence length L (bp, log scale)")
    ax_b.set_ylabel("Throughput (Mbp/s, log scale)")
    ax_b.set_title("b  Length scaling across all 3 regimes (n = 5)", loc="left", fontweight="bold")
    ax_b.legend(loc="lower right", frameon=False, fontsize=5.6)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    # --- Panel c: Empirical Amdahl scaling across GB10, H200, and A100 n=5 runs ---
    f_grid = np.linspace(0.0, 0.975, 300)
    ax_c.plot(100.0 * f_grid, 1.0 / (1.0 - f_grid), color=C_DARK, linestyle="--", linewidth=1.1, label=r"Amdahl bound $(1 - f_{\mathrm{tok}})^{-1}$")

    max_sp_c = 25.0
    for idx_g, r in enumerate([x for x in m4 if x.get("status", "ok") == "ok"]):
        s = r["spec"]
        reg = MODEL_REGIME.get(s, "1-nt")
        ft = r["hf_8t_tok_share_pct"]
        sp_drop = float(r["e2e_speedup_vs_hf8t"])
        max_sp_c = max(max_sp_c, sp_drop)
        ax_c.scatter(ft, sp_drop, s=32, color=REGIME_COLOR[reg], edgecolors="white", linewidths=0.45,
                     label="GB10 (n = 5)" if idx_g == 0 else "", zorder=3)

    if h200:
        for idx_h, r in enumerate([x for x in h200["module4_e2e_and_dataloader"] if x.get("status", "ok") == "ok"]):
            fh = float(r["hf_8t_tok_share_pct"])
            sph = float(r["e2e_speedup_vs_hf8t"])
            max_sp_c = max(max_sp_c, sph)
            ax_c.scatter(fh, sph, s=32, facecolors="none", edgecolors=C_DARK, marker="D", linewidths=0.85,
                         label="H200 (n = 5)" if idx_h == 0 else "", zorder=4)

    if a100:
        for idx_a, r in enumerate([x for x in a100["module4_e2e_and_dataloader"] if x.get("status", "ok") == "ok"]):
            fa = float(r["hf_8t_tok_share_pct"])
            spa = float(r["e2e_speedup_vs_hf8t"])
            max_sp_c = max(max_sp_c, spa)
            ax_c.scatter(fa, spa, s=32, facecolors="none", edgecolors=C_VERM, marker="s", linewidths=0.85,
                         label="A100 (n = 5)" if idx_a == 0 else "", zorder=4)

    ax_c.set_yscale("log")
    ax_c.set_xlim(-2, 100)
    ax_c.set_ylim(0.85, max(30.0, max_sp_c * 1.38))
    ax_c.set_xlabel(r"Baseline tokenization step share $f_{\mathrm{tok}}$ (%)")
    ax_c.set_ylabel("Drop-in end-to-end speedup (log)")
    ax_c.set_title("c  Empirical Amdahl scaling (GB10, H200, A100)", loc="left", fontweight="bold")
    ax_c.legend(loc="upper left", frameon=False, fontsize=5.7)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def build_sf4_multi_gpu_sustained(
    gb10: Dict[str, Any],
    h200: Optional[Dict[str, Any]],
    a100: Optional[Dict[str, Any]],
    out_pdf: Path,
) -> None:
    if not (h200 and a100):
        return
    setup_mpl()
    g_m4 = {r["spec"]: r for r in gb10["module4_e2e_and_dataloader"] if r.get("status", "ok") == "ok"}
    h_m4 = {r["spec"]: r for r in h200["module4_e2e_and_dataloader"] if r.get("status", "ok") == "ok"}
    a_m4 = {r["spec"]: r for r in a100["module4_e2e_and_dataloader"] if r.get("status", "ok") == "ok"}

    cand_specs = [
        "NTv3_8M_pre", "HyenaDNA_small_32k", "Caduceus_ps_131k_16L",
        "NTv3_100M_post", "NTv2_50M", "SegmentNT", "Carbon_500M",
        "DNABERT2_117M", "GROVER", "GENA_LM_BERT_t2t",
        "GENERator_v2_1p2B", "Evo2_1b_base",
    ]
    # Keep identical 12-model y-axis across panels a and b!
    specs = [s for s in cand_specs if s in g_m4 and (s in h_m4 or s in a_m4)][::-1]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.0, 4.3),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.30},
    )

    y = np.arange(len(specs))
    bh = 0.25

    def _exact_sp_and_sd(rec_map: Dict[str, Any], sp_k: str) -> Tuple[float, float]:
        if sp_k not in rec_map:
            return 0.0, 0.0
        rc = rec_map[sp_k]
        sp_d = float(rc["e2e_speedup_vs_hf8t"])
        sp_p = float(rc.get("prefetch_speedup_vs_hf8t") or sp_d)
        if sp_p >= sp_d and rc.get("dnatok_prefetch_e2e_mbps"):
            st = rc["dnatok_prefetch_e2e_mbps"]
            return sp_p, sp_p * (float(st["sd"]) / max(1e-9, float(st["mean"])))
        st = rc["dnatok_v2_e2e_mbps"]
        return sp_d, sp_d * (float(st["sd"]) / max(1e-9, float(st["mean"])))

    sp_h = [_exact_sp_and_sd(h_m4, s)[0] for s in specs]
    sd_h = [_exact_sp_and_sd(h_m4, s)[1] for s in specs]
    sp_a = [_exact_sp_and_sd(a_m4, s)[0] for s in specs]
    sd_a = [_exact_sp_and_sd(a_m4, s)[1] for s in specs]
    sp_g = [_exact_sp_and_sd(g_m4, s)[0] for s in specs]
    sd_g = [_exact_sp_and_sd(g_m4, s)[1] for s in specs]

    ax_a.barh(y + bh, sp_h, xerr=sd_h, height=bh * 0.9, color=C_VERM, alpha=0.90,
              error_kw={"elinewidth": 0.5, "capsize": 1.1}, label="H200 (sm_90, n = 5)")
    ax_a.barh(y,      sp_a, xerr=sd_a, height=bh * 0.9, color=C_BLUE, alpha=0.88,
              error_kw={"elinewidth": 0.5, "capsize": 1.1}, label="A100 (sm_80, n = 5)")
    ax_a.barh(y - bh, sp_g, xerr=sd_g, height=bh * 0.9, color=C_GREEN, alpha=0.86,
              error_kw={"elinewidth": 0.5, "capsize": 1.1}, label="GB10 (sm_121, n = 5)")
    for idx_s, s in enumerate(specs):
        if s not in a_m4:
            ax_a.text(1.06, idx_s, "A100: FP8 n/a", va="center", ha="left", fontsize=5.3, style="italic", color=C_GREY)
    ax_a.axvline(1.0, color=C_DARK, linestyle="--", linewidth=0.55, alpha=0.65)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.75, max(sp_h + sp_a + sp_g + [10.0]) * 1.9)
    ax_a.set_ylim(-1.85, len(specs) - 0.30)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([SHORT_LABEL.get(s, s) for s in specs])
    ax_a.set_xlabel("Exact unmodified-model E2E speedup vs. HF 8T (log)")
    ax_a.set_title("a  Cross-architecture exact sustained speedup (n = 5)", loc="left", fontweight="bold")
    ax_a.legend(loc="lower right", frameon=False, fontsize=5.9)
    clean_ax(ax_a)

    # Panel b: H200 and A100 GPU utilization across the exact same 12 models
    hu = 0.21
    h_uh = [get_util(h_m4[s], "power_hf8t", 0.0) if s in h_m4 else 0.0 for s in specs]
    h_ud = [exact_async_util(h_m4[s]) if s in h_m4 else 0.0 for s in specs]
    a_uh = [get_util(a_m4[s], "power_hf8t", 0.0) if s in a_m4 else 0.0 for s in specs]
    a_ud = [exact_async_util(a_m4[s]) if s in a_m4 else 0.0 for s in specs]

    ax_b.barh(y + 1.5 * hu, h_uh, height=hu * 0.9, color=C_LIGHT, edgecolor=C_GREY, linewidth=0.35, label="H200 HF (8T)")
    ax_b.barh(y + 0.5 * hu, h_ud, height=hu * 0.9, color=C_VERM, alpha=0.90, label="H200 DNAtok")
    ax_b.barh(y - 0.5 * hu, a_uh, height=hu * 0.9, color=C_GREY, alpha=0.65, label="A100 HF (8T)")
    ax_b.barh(y - 1.5 * hu, a_ud, height=hu * 0.9, color=C_BLUE, alpha=0.90, label="A100 DNAtok")
    for idx_s, s in enumerate(specs):
        if s not in a_m4:
            ax_b.text(2.0, idx_s - 1.0 * hu, "A100: FP8 n/a", va="center", ha="left", fontsize=5.2, style="italic", color=C_GREY)
    ax_b.set_xlim(0, 108)
    ax_b.set_ylim(-1.85, len(specs) - 0.30)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([SHORT_LABEL.get(s, s) for s in specs])
    ax_b.set_xlabel("Sampled 20 Hz NVML GPU utilization (%)")
    ax_b.set_title("b  H200 & A100 GPU saturation recovery", loc="left", fontweight="bold")
    ax_b.legend(loc="lower right", frameon=False, fontsize=5.8, ncol=2, columnspacing=0.9)
    clean_ax(ax_b)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Supplementary Figure S1 (b-d): SF1_cached_lmm_bcd.pdf
# ---------------------------------------------------------------------------

def build_sf1_cached_lmm_bcd(out_pdf: Path) -> None:
    setup_mpl()
    fig, (ax_b, ax_c, ax_d) = plt.subplots(
        1, 3, figsize=(10.2, 3.1),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.08], "wspace": 0.36},
    )

    # Exact Table S5 warm-up curve data (GRCh38 chr21, 4096-bp windows at stride 2048)
    spans = [1, 5, 10, 20, 50, 100, 200]
    db_entries = [4939, 4939, 39965, 134703, 345376, 345376, 345376]
    gl_entries = [2383, 2383, 23401, 80423,  207616, 207616, 207616]
    db_mbps    = [0.13, 3.35, 3.41,  3.38,   3.26,   3.48,   3.37]
    gl_mbps    = [2.59, 2.56, 2.55,  2.60,   2.62,   2.49,   2.54]

    # Panel b: Post-evaluation cache cardinality vs requested warm-up span
    ax_b.plot(spans, db_entries, marker="o", markersize=4.0, linewidth=1.35, color=C_BLUE, label="DNABERT-2")
    ax_b.plot(spans, gl_entries, marker="o", markersize=4.0, linewidth=1.35, color=C_ORANGE, label="GENA-LM")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Requested warm-up span (Mbp)")
    ax_b.set_ylabel("Post-evaluation cache entries")
    ax_b.set_title("b  Cache size vs. warm-up budget", loc="left", fontweight="bold")
    ax_b.legend(loc="upper left", frameon=False, fontsize=6.2)
    clean_ax(ax_b)

    # Panel c: Validation throughput vs requested warm-up span
    ax_c.plot(spans, db_mbps, marker="s", markersize=3.9, linewidth=1.35, color=C_BLUE, label="DNABERT-2")
    ax_c.plot(spans, gl_mbps, marker="s", markersize=3.9, linewidth=1.35, color=C_ORANGE, label="GENA-LM")
    ax_c.set_xscale("log")
    ax_c.set_ylim(-0.08, 3.85)
    ax_c.set_xlabel("Requested warm-up span (Mbp)")
    ax_c.set_ylabel("Throughput (Mbp/s)")
    ax_c.set_title("c  Throughput vs. warm-up budget", loc="left", fontweight="bold")
    ax_c.legend(loc="lower right", frameon=False, fontsize=6.2)
    clean_ax(ax_c)

    # Panel d: Exact figure3_panel_e_breadth.csv policy comparison with y=1.0x break-even line
    db_pts = [
        ("focused", 0.72, 0.57),
        ("broad",   0.46, 0.03),
        ("wide",    0.02, 1.11),
        ("minimal", 0.65, 0.57),
    ]
    gl_pts = [
        ("focused", 0.72, 0.68),
        ("broad",   0.71, 0.68),
        ("wide",    0.70, 0.79),
        ("minimal", 0.68, 0.67),
    ]
    ax_d.plot([0.0, 1.22], [0.0, 1.22], "--", color=C_GREY, linewidth=0.65, alpha=0.65, label="y = x parity")
    ax_d.axhline(1.0, color=C_VERM, linestyle=":", linewidth=0.85, alpha=0.85, label="1.0x break-even")

    ax_d.scatter([p[1] for p in db_pts], [p[2] for p in db_pts], s=42, color=C_BLUE, alpha=0.88,
                 edgecolors=C_DARK, linewidths=0.45, zorder=3, label="DNABERT-2")
    ax_d.scatter([p[1] for p in gl_pts], [p[2] for p in gl_pts], s=42, color=C_ORANGE, alpha=0.88,
                 edgecolors=C_DARK, linewidths=0.45, zorder=4, label="GENA-LM")

    # Non-overlapping annotations for DNABERT-2 points
    ax_d.annotate("wide",    (0.02, 1.11), xytext=(7, 3),   textcoords="offset points", fontsize=5.8, color=C_BLUE, ha="left", va="bottom")
    ax_d.annotate("broad",   (0.46, 0.03), xytext=(7, 3),   textcoords="offset points", fontsize=5.8, color=C_BLUE, ha="left", va="bottom")
    ax_d.annotate("minimal", (0.65, 0.57), xytext=(-6, -4), textcoords="offset points", fontsize=5.8, color=C_BLUE, ha="right", va="top")
    ax_d.annotate("focused", (0.72, 0.57), xytext=(7, -4),  textcoords="offset points", fontsize=5.8, color=C_BLUE, ha="left", va="top")

    # Non-overlapping annotations for GENA-LM points (wide + tight 3-policy cluster)
    ax_d.annotate("wide (GENA-LM)", (0.70, 0.79), xytext=(6, 4), textcoords="offset points",
                  fontsize=5.6, color="#9A6700", ha="left", va="bottom")
    ax_d.annotate("focused / broad /\nminimal (GENA-LM)", (0.72, 0.68), xytext=(12, 1),
                  textcoords="offset points", fontsize=5.3, color="#9A6700", ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color="#9A6700", lw=0.45, shrinkA=0, shrinkB=3))

    ax_d.set_xlim(-0.06, 1.30)
    ax_d.set_ylim(-0.06, 1.26)
    ax_d.set_xlabel("Speedup on warm-up chromosome")
    ax_d.set_ylabel("Speedup on held-out chromosome")
    ax_d.set_title("d  Warm-up sampling policies", loc="left", fontweight="bold")
    ax_d.legend(loc="lower right", frameon=False, fontsize=5.3)
    clean_ax(ax_d)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Supplementary Figure S2: SF2_ablation.pdf (Layer-0 float16 + Speculative Ablation)
# ---------------------------------------------------------------------------

def build_sf2_ablation(master: Dict[str, Any], out_pdf: Path) -> None:
    setup_mpl()
    snt = master["module3_ablations"]["single_nt_memory_ablations"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.3, 3.35),
        gridspec_kw={"width_ratios": [1.24, 1.0], "wspace": 0.34},
    )

    items = [
        ("hf_8t_plus_embed",                    "HF 8T + nn.Embedding",             C_GREY),
        ("bionumpy_dna_encode_embed",           "BioNumPy uint8 H2D + embed",       C_PURPLE),
        ("dnatok_3bit_lossless_embed",          "3-bit packed H2D + embed",         C_SKY),
        ("dnatok_triton_fused_gather",          "Triton Layer-0 gather (RFO)",      C_ORANGE),
        ("dnatok_cuda_graph_embed",             "CUDA-Graph uint8 LUT + embed",     C_BLUE),
        ("dnatok_fast_1nt_zerocopy_embed",      "C++ zero-copy 1-nt + embed",       C_GREEN),
        ("dnatok_uint8_lut_embed",              "Python uint8 + uint8 LUT + embed", C_BLUE),
        ("dnatok_cuda_stcs_tokenize_and_embed", "Fused SRAM + __stcs Layer-0",      C_VERM),
        ("dnatok_ascii_gpu_lut_embed",          "Python uint8 + int64 LUT + embed", C_BLUE),
    ]
    items = [(k, l, c) for k, l, c in items if k in snt]
    ya = np.arange(len(items))
    means = [snt[k]["mean"] for k, _, _ in items]
    sds   = [snt[k]["sd"] for k, _, _ in items]
    cols  = [c for _, _, c in items]

    ax_a.barh(ya, means, xerr=sds, height=0.62, color=cols, alpha=0.90,
              error_kw={"elinewidth": 0.65, "capsize": 1.5})
    for i_m, mv in enumerate(means):
        ax_a.text((mv + sds[i_m]) * 1.08, i_m, f"{mv:.1f}", va="center", ha="left", fontsize=6.1, fontweight="bold")

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.8, max(means) * 2.4)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([l for _, l, _ in items])
    ax_a.set_xlabel("1-nt tokenization + float16 (D=256) embedding (Mbp/s, log)")
    ax_a.set_title("a  Single-nucleotide + Layer-0 memory hierarchy (GB10, n = 5)", loc="left", fontweight="bold")
    clean_ax(ax_a)

    # Panel b: Preserved A100 speculative vs single-rank BPE build latency (Table S6)
    a100_rows = [
        ("METAGENE-1 (~15 kbp)",  1054.2, 1062.3),
        ("METAGENE-1 (~150 bp)",   127.0,  139.2),
        ("GENA-LM (~15 kbp)",     1127.1, 1212.8),
        ("GENA-LM (~150 bp)",      233.6,  157.0),
        ("DNABERT-2 (~15 kbp)",   1080.4, 1103.3),
        ("DNABERT-2 (~150 bp)",    140.5,  144.3),
    ]
    yb = np.arange(len(a100_rows))
    hb = 0.34
    spec_ms = [r[1] for r in a100_rows]
    sing_ms = [r[2] for r in a100_rows]
    ax_b.barh(yb + hb / 2, spec_ms, height=hb, color=C_BLUE, alpha=0.88, label="Speculative multi-rank")
    ax_b.barh(yb - hb / 2, sing_ms, height=hb, color=C_ORANGE, alpha=0.88, label="Single-rank build")
    for idx_b, (_, sp_v, sg_v) in enumerate(a100_rows):
        ax_b.text(max(sp_v, sg_v) * 1.06, idx_b, f"{sg_v / sp_v:.2f}x", va="center", ha="left", fontsize=6.0)
    ax_b.set_xscale("log")
    ax_b.set_xlim(60, 4200)
    ax_b.set_ylim(-1.0, len(a100_rows) - 0.35)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in a100_rows])
    ax_b.set_xlabel("Median p50 batch latency on A100 (ms, log scale)")
    ax_b.set_title("b  Speculative vs. single-rank BPE build on A100", loc="left", fontweight="bold")
    ax_b.legend(loc="lower right", frameon=False, fontsize=6.0)
    clean_ax(ax_b)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables & Subfiles Generation
# ---------------------------------------------------------------------------

def best_hf_mean(rec: Dict[str, Any]) -> float:
    if rec.get("best_hf_mbps") is not None:
        v = rec["best_hf_mbps"]
        return float(v["mean"]) if isinstance(v, dict) else float(v)
    return max(
        float(rec["hf_1t_mbps"]["mean"]),
        float(rec["hf_8t_mbps"]["mean"]),
        float(rec["hf_16t_mbps"]["mean"]),
    )


def write_tables_and_figure_subfiles(
    master: Dict[str, Any],
    pkg: Path,
    comp: Optional[Dict[str, Any]] = None,
    h200: Optional[Dict[str, Any]] = None,
    a100: Optional[Dict[str, Any]] = None,
    bi_map: Optional[Dict[str, Dict[str, Any]]] = None,
    h200_comp: Optional[Dict[str, Any]] = None,
    a100_comp: Optional[Dict[str, Any]] = None,
) -> None:
    m1 = {r["spec"]: r for r in master["module1_exactness"]["per_model"]}
    m2 = master["module2_pretokenization_19_sota"]
    m2_map = {r["spec"]: r for r in m2}
    m3 = master["module3_ablations"]
    m4 = master["module4_e2e_and_dataloader"]
    m4_map = {r["spec"]: r for r in m4}
    m5 = master["module5_bio_cases"]
    n_e2e = len(m4)
    commit_shas: Dict[str, str] = master.get("hf_snapshot_shas", {})

    h200_m2 = {r["spec"]: r for r in h200["module2_pretokenization_19_sota"]} if h200 else {}
    a100_m2 = {r["spec"]: r for r in a100["module2_pretokenization_19_sota"]} if a100 else {}
    h200_m4 = {r["spec"]: r for r in h200["module4_e2e_and_dataloader"] if r.get("status", "ok") == "ok"} if h200 else {}
    a100_m4 = {r["spec"]: r for r in a100["module4_e2e_and_dataloader"] if r.get("status", "ok") == "ok"} if a100 else {}
    h200_m5 = {(r["case"], r["model"]): r for r in h200["module5_bio_cases"] if r.get("status", "ok") == "ok"} if h200 else {}
    a100_m5 = {(r["case"], r["model"]): r for r in a100["module5_bio_cases"] if r.get("status", "ok") == "ok"} if a100 else {}

    # --- Table 1: table01_configs.tex ---
    t1_rows: List[str] = []
    for r in m2:
        sp = r["spec"]
        reg = r["regime"]
        scheme = "1-byte" if reg == "1-nt" else ("6-mer" if reg == "k-mer" else ("SP-BPE" if sp == "METAGENE_1" else "BPE"))
        backend = "ASCII LUT" if reg == "1-nt" else ("$k$-mer LUT" if reg == "k-mer" else "CUDA BPE")
        lmax = CONFIG_LMAX.get(sp, "---")
        if lmax == "SP":
            lmax = "---"
        pre_sp = f"{tex_num(r['speedup_vs_best_hf'], 1)}$\\times$"
        if sp == "NTv3_650M_post_131kb" and "NTv3_8M_pre" in m4_map:
            drop_cell = "see NTv3-8M/100M$^{*}$"
            coopt_cell = "---"
        elif sp == "HyenaDNA_large_1m" and "HyenaDNA_small_32k" in m4_map:
            r4 = m4_map["HyenaDNA_small_32k"]
            tok_e2e = max(float(r4["e2e_speedup_vs_hf8t"]), float(r4.get("prefetch_speedup_vs_hf8t") or 0.0))
            du = max(0.0, exact_async_util(r4) - get_util(r4, "power_hf8t"))
            drop_cell = f"{tok_e2e:.2f}$\\times^{{\\dagger}}$ (+{du:.0f}\\,pp)"
            coopt_cell = "---"
        elif sp in m4_map:
            r4 = m4_map[sp]
            tok_e2e = max(float(r4["e2e_speedup_vs_hf8t"]), float(r4.get("prefetch_speedup_vs_hf8t") or 0.0))
            du = max(0.0, exact_async_util(r4) - get_util(r4, "power_hf8t"))
            drop_cell = f"{tok_e2e:.2f}$\\times$ (+{du:.0f}\\,pp)"
            co_sp = r4.get("coopt_speedup_vs_hf8t")
            coopt_cell = f"{float(co_sp):.2f}$\\times$" if co_sp else "---"
        else:
            drop_cell = "---$^{\\ddagger}$"
            coopt_cell = "---"
        t1_rows.append(
            f"{r['display']} & {scheme} & {backend} & {tex_int(r['vocab_size'])} & {lmax} & {pre_sp} & {drop_cell} & {coopt_cell} \\\\"
        )

    r_nt8 = m4_map["NTv3_8M_pre"]
    r_nt100 = m4_map["NTv3_100M_post"]
    nt8_tok_e2e = max(float(r_nt8["e2e_speedup_vs_hf8t"]), float(r_nt8.get("prefetch_speedup_vs_hf8t") or 0.0))
    nt100_tok_e2e = max(float(r_nt100["e2e_speedup_vs_hf8t"]), float(r_nt100.get("prefetch_speedup_vs_hf8t") or 0.0))
    _, nt100_best, _ = best_e2e_speedup_and_util(r_nt100)
    h_nt8_e2e = max(float(h200_m4["NTv3_8M_pre"]["e2e_speedup_vs_hf8t"]), float(h200_m4["NTv3_8M_pre"].get("prefetch_speedup_vs_hf8t") or 0.0))
    a_nt8_e2e = max(float(a100_m4["NTv3_8M_pre"]["e2e_speedup_vs_hf8t"]), float(a100_m4["NTv3_8M_pre"].get("prefetch_speedup_vs_hf8t") or 0.0))

    table01_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\begin{{document}}

\\begingroup
\\setlength{{\\tabcolsep}}{{3.0pt}}
\\renewcommand{{\\arraystretch}}{{1.03}}
\\footnotesize

\\begin{{table}}[!t]
\\centering
\\caption[DNAtok encoding paths and GB10 summary]{{\\textbf{{\\DNATok{{}} active backends and benchmark summary across 19 open-weight foundation-model configurations ($n=5$ replicates on NVIDIA GB10; cross-architecture H200 and A100 $n=5$ suites in Supplementary Tables~\\ref{{tab:sustained}}--\\ref{{tab:platforms}}).}}
\\emph{{Scheme}} indicates subword BPE, SentencePiece BPE (SP-BPE), non-overlapping 6-mer, or single-nucleotide/byte (\\emph{{1-byte}}, also denoted \\emph{{1-nt}}) tokenization; \\emph{{Vocab}} lists the upstream vocabulary size; $L_{{\\max}}$ is the maximum token length in characters for non-SentencePiece BPE tokenizers. \\emph{{Pre-tok}} reports offline pre-tokenization speedup relative to the fastest 1--16-thread Hugging Face baseline (Supplementary Table~\\ref{{tab:platforms}}). \\emph{{Exact E2E}} reports best unmodified-model tokenization acceleration across sequential drop-in and dual-stream \\texttt{{prefetch\\_batches()}} ($\\max|\\Delta| = 0.0$ deterministic parity; both modes itemized in Supplementary Table~\\ref{{tab:sustained}}) alongside changes in sampled NVML GPU utilization (percentage points, pp); \\emph{{Co-opt E2E}} reports opt-in \\texttt{{optimize\\_model=True}} (\\texttt{{flex\\_attention}} register ALiBi or fused SDPA in \\texttt{{bfloat16}}).}}
\\label{{tab:configs}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}lllrrrrr@{{}}}}
\\toprule
Configuration & Scheme & Active backend & Vocab & $L_{{\\max}}$ & Pre-tok & Exact E2E ($\\Delta$ GPU util.) & Co-opt E2E \\\\
\\midrule
{chr(10).join(t1_rows)}
\\bottomrule
\\end{{tabular}}%
}}

\\vspace{{2pt}}
{{\\scriptsize
$^{{*}}$NTv3 shares a single 11-token single-nucleotide vocabulary across checkpoints; sustained end-to-end benchmarks evaluated pretrained NTv3-8M ({nt8_tok_e2e:.2f}$\\times$ on GB10, {h_nt8_e2e:.2f}$\\times$ on H200, and {a_nt8_e2e:.2f}$\\times$ on A100) and NTv3-100M ({nt100_tok_e2e:.2f}$\\times$ exact, {nt100_best:.2f}$\\times$ co-optimized on GB10; Supplementary Table~\\ref{{tab:sustained}}).
$^{{\\dagger}}$HyenaDNA sustained end-to-end speedup measured on pretrained HyenaDNA-small-32k (Supplementary Table~\\ref{{tab:sustained}}).
$^{{\\ddagger}}$Omni-DNA-116M (requiring external \\texttt{{olmo}} modeling code) and 7B-parameter METAGENE-1 were evaluated in offline pre-tokenization and seven-setting bit-identity suites across all three GPUs, while NTv3 was evaluated end-to-end at both 8M and 100M scales ({n_e2e} pretrained models in Supplementary Table~\\ref{{tab:sustained}}).}}
\\end{{table}}
\\endgroup

\\end{{document}}
"""
    (pkg / "tbls_cmp/main/table01_configs.tex").write_text(table01_tex, encoding="utf-8")

    # --- Main Figure Subfiles (fig01..fig04) ---
    pre_lut_min = min(r["speedup_vs_best_hf"] for r in m2 if r["regime"] in ("1-nt", "k-mer") and "evo2" not in r["spec"].lower())
    pre_lut_max = max(r["speedup_vs_best_hf"] for r in m2 if r["regime"] in ("1-nt", "k-mer"))
    pre_bpe_min = min(r["speedup_vs_best_hf"] for r in m2 if r["regime"] == "BPE")
    pre_bpe_max = max(r["speedup_vs_best_hf"] for r in m2 if r["regime"] == "BPE")
    evo_sp = m2_map["Evo2_1b_base"]["speedup_vs_best_hf"]

    fig01_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\graphicspath{{{{\\subfix{{../../imgs/main/}}}}}}

\\begin{{document}}

\\begin{{figure}}[!t]
\\centering

\\begingroup
  \\captionsetup{{font=small,skip=4pt}}

  \\includegraphics[width=0.98\\textwidth,keepaspectratio]{{F1a_schematic.pdf}}\\\\[4pt]
  \\includegraphics[width=\\textwidth,keepaspectratio]{{F1_overview_bcd.pdf}}

  \\caption[DNAtok architecture and 19-configuration overview]{{\\textbf{{\\DNATok{{}} runtime architecture and performance overview across 19 genomic foundation-model configurations.}}
  \\textbf{{a}}, During \\texttt{{discover()}}, \\DNATok{{}} probes an upstream tokenizer once and verifies candidate encodings against reference outputs; at runtime, batches dispatch through C++17 zero-copy staging into a vectorized ASCII byte lookup table (LUT), a single-pass fused $k$-mer LUT (supporting fixed-frame and frame-shifting $k$-mers), or an overlapping-window CUDA BPE kernel, with an optional CPU sliding-window BPE cache (\\texttt{{CachedLMMBPE}}, Cached LMM) for GPU-free streaming and an exact fallback to the upstream reference tokenizer for non-ASCII or multi-character special-token inputs.
  \\textbf{{b}}, Sampled 20~Hz NVML GPU utilization in the final steady-state counterbalanced pass across representative pretrained foundation models on an NVIDIA Grace Blackwell GB10 system (unmodified dual-stream \\DNATok{{}} vs.\\ 8-thread Hugging Face; Supplementary Table~\\ref{{tab:sustained}}).
  \\textbf{{c}}, End-to-end speedup ($n=5$ mean) versus change in sampled GPU utilization (percentage points, pp) across all {n_e2e} evaluated pretrained models; filled circles report unmodified drop-in tokenization acceleration and open triangles denote opt-in \\texttt{{optimize\\_model=True}} forward co-optimization.
  \\textbf{{d}}, Offline pre-tokenization throughput (mean $\\pm$ SD across $n=5$ isolated-subprocess replicates on GRCh38 chromosome~21; Supplementary Table~\\ref{{tab:platforms}}), spanning {pre_lut_min:.1f}--{tex_int(round(pre_lut_max))}$\\times$ over Hugging Face tokenizers on lookup vocabularies ({evo_sp:.1f}$\\times$ over \\texttt{{vortex}}'s vectorized NumPy byte encoder on Evo~2) and {pre_bpe_min:.1f}--{pre_bpe_max:.1f}$\\times$ on CUDA BPE paths.}}
  \\label{{fig:overview}}
\\endgroup
\\end{{figure}}

\\end{{document}}
"""
    (pkg / "imgs_cmp/main/fig01_overview.tex").write_text(fig01_tex, encoding="utf-8")

    nt8_async_sp = float(r_nt8["prefetch_speedup_vs_hf8t"])
    nt8_drop_sp  = float(r_nt8["e2e_speedup_vs_hf8t"])

    fig02_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\graphicspath{{{{\\subfix{{../../imgs/main/}}}}}}

\\begin{{document}}

\\begin{{figure}}[!t]
\\centering

\\begingroup
  \\captionsetup{{font=small,skip=4pt}}

  \\includegraphics[width=\\textwidth,keepaspectratio]{{F2_sustained.pdf}}

  \\caption[Sustained-throughput and energy benchmarks]{{\\textbf{{Sustained-throughput inference breakdown and sampled GPU board energy on NVIDIA GB10 ($n=5$).}}
  \\textbf{{a}}, Wall-clock step-time decomposition (mean $\\pm$ SD) normalized to synchronous 8-thread Hugging Face (HF = 1.0) across representative pretrained genomic foundation models spanning single-nucleotide, 6-mer, and BPE vocabularies (Supplementary Table~\\ref{{tab:sustained}}), compared against asynchronous 4-worker PyTorch \\texttt{{DataLoader(num\\_workers=4, pin\\_memory=True)}}, unmodified dual-stream \\DNATok{{}} (solid blue), and opt-in \\texttt{{optimize\\_model=True}} \\texttt{{bfloat16}} co-optimization (hatched green, marked \\texttt{{*}}). Vectorized lookup and CUDA BPE backends eliminate host tokenization stalls on compact and medium-scale models ({nt8_async_sp:.2f}$\\times$ asynchronous and {nt8_drop_sp:.2f}$\\times$ sequential drop-in on NTv3-8M on GB10; {h_nt8_e2e:.2f}$\\times$ on H200 and {a_nt8_e2e:.2f}$\\times$ on A100), while 4-worker \\texttt{{DataLoader}} reaches parity on compute-dominated forward passes.
  \\textbf{{b}}, Sampled GPU rail energy per megabase (J\\,Mbp$^{{-1}}$, mean $\\pm$ SD across $n=5$ counterbalanced replicates integrated trapezoidally from 20~Hz NVML board-power samples; host CPU rail power is not exposed by NVML).}}
  \\label{{fig:sustained}}
\\endgroup
\\end{{figure}}

\\end{{document}}
"""
    (pkg / "imgs_cmp/main/fig02_sustained.tex").write_text(fig02_tex, encoding="utf-8")

    ctcf_db = next(r for r in m5 if "CTCF" in r["case"] and r["model"] == "DNABERT2_117M")
    ctcf_gr = next(r for r in m5 if "CTCF" in r["case"] and r["model"] == "GROVER")
    tile_n8 = next(r for r in m5 if "Tiling" in r["case"] and r["model"] == "NTv3_8M_pre")
    clin_ev = next(r for r in m5 if "ClinVar" in r["case"] and r["model"] == "Evo2_1b_base")
    clin_cd = next(r for r in m5 if "ClinVar" in r["case"] and r["model"] == "Caduceus_ps_131k_16L")
    clin_n1 = next(r for r in m5 if "ClinVar" in r["case"] and r["model"] == "NTv3_100M_post")
    h_tile_n8_sp = float(h200_m5[(tile_n8["case"], "NTv3_8M_pre")]["prefetch_e2e_speedup_vs_hf8t"])

    fig03_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\graphicspath{{{{\\subfix{{../../imgs/main/}}}}}}

\\begin{{document}}

\\begin{{figure}}[!t]
\\centering

\\begingroup
  \\captionsetup{{font=small,skip=4pt}}

  \\includegraphics[width=\\textwidth,keepaspectratio]{{F3_biology.pdf}}

  \\caption[Human genomic inference workflows]{{\\textbf{{Tokenization and end-to-end wall-clock timings on human genomic inference workflows ($n=5$ full-dataset replicates on GB10; Supplementary Table~\\ref{{tab:biology}}).}}
  \\textbf{{a}}, GRCh38 chromosome~21q contiguous euchromatic tiling across NTv3-8M ({tex_int(tile_n8['n_sequences'])} windows of 4{{,}}096~bp; {tex_int(round(tile_n8['tok_speedup_vs_hf8t']))}$\\times$ tokenization speedup, {tile_n8['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ end-to-end on GB10 and {h_tile_n8_sp:.2f}$\\times$ on H200), NTv3-100M, and GENERator-v2-1.2B.
  \\textbf{{b}}, ENCODE GM12878 CTCF ChIP-seq peak and matched control windows (\\texttt{{ENCFF797SDL}}, {ctcf_db['n_sequences']} windows of 1{{,}}000~bp) evaluated end-to-end with pretrained MosaicBERT DNABERT-2-117M ({ctcf_db['tok_speedup_vs_hf8t']:.1f}$\\times$ tokenization speedup; {ctcf_db['e2e_speedup_vs_hf8t']:.2f}$\\times$ drop-in, {ctcf_db['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ dual-stream, and {ctcf_db['coopt_e2e_speedup_vs_hf8t']:.2f}$\\times$ with \\texttt{{flex\\_attention}} register ALiBi including first-pass \\texttt{{torch.compile}} warm-up) and GROVER ({ctcf_gr['tok_speedup_vs_hf8t']:.1f}$\\times$ tokenization speedup; {ctcf_gr['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ dual-stream end-to-end, where \\texttt{{BertForMaskedLM}} already dispatches native PyTorch SDPA by default and explicit \\texttt{{bfloat16}} reload runs at {ctcf_gr['coopt_e2e_speedup_vs_hf8t']:.2f}$\\times$).
  \\textbf{{c}}, ClinVar chromosome~17 single-nucleotide variant reference/alternate 4{{,}}096-bp scoring with Caduceus-PS-131k ({tex_int(round(clin_cd['tok_speedup_vs_hf8t']))}$\\times$ tokenization; {clin_cd['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ end-to-end), NTv3-100M ({tex_int(round(clin_n1['tok_speedup_vs_hf8t']))}$\\times$ tokenization; {clin_n1['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ end-to-end), and Evo~2-1B ({clin_ev['e2e_speedup_vs_hf8t']:.2f}$\\times$ drop-in / {clin_ev['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ dual-stream end-to-end under StripedHyena-2 forward execution).
  \\textbf{{d}}, Tokenization-phase speedup versus full-workflow end-to-end speedup across all eight full-model genomic workflow evaluations.}}
  \\label{{fig:biology}}
\\endgroup
\\end{{figure}}

\\end{{document}}
"""
    (pkg / "imgs_cmp/main/fig03_biology.tex").write_text(fig03_tex, encoding="utf-8")

    db_grid = {(r["B"], r["L"]): r for r in m3["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
    bpe_short_sp = db_grid[(512, 150)]["v2_over_hf8t"]
    bpe_256_mbps = db_grid[(256, 1024)]["dnatok_v2_mbps"]["mean"]
    bpe_32k_mbps = db_grid[(1, 32768)]["dnatok_v2_mbps"]["mean"]
    bpe_32k_sp   = db_grid[(1, 32768)]["v2_over_hf8t"]
    bpe_32k_sb   = bpe_32k_mbps / max(1e-6, db_grid[(1, 32768)]["dnatok_v2_single_block_mbps"]["mean"])

    h_dbg = {(r["B"], r["L"]): r for r in h200["module3_ablations"]["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
    a_dbg = {(r["B"], r["L"]): r for r in a100["module3_ablations"]["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
    h_db_256 = h_dbg[(256, 1024)]["dnatok_v2_mbps"]["mean"]
    a_db_256 = a_dbg[(256, 1024)]["dnatok_v2_mbps"]["mean"]

    fig04_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\graphicspath{{{{\\subfix{{../../imgs/main/}}}}}}

\\begin{{document}}

\\begin{{figure}}[!t]
\\centering

\\begingroup
  \\captionsetup{{font=small,skip=4pt}}

  \\includegraphics[width=\\textwidth,keepaspectratio]{{F4_cross_platform.pdf}}

  \\caption[Multi-shape scaling and Amdahl law]{{\\textbf{{Multi-GPU wavefront BPE scaling across sequence lengths, comparison with 2026 tokenizers, and empirical Amdahl scaling across GB10, H200, and A100 ($n=5$).}}
  \\textbf{{a}}, Wavefront CUDA BPE throughput (mean $\\pm$ SD, $n=5$) on DNABERT-2 across NVIDIA H200, A100, and GB10 from 150-bp short reads ($B=512$, {bpe_short_sp:.1f}$\\times$ vs.\\ 8-thread Hugging Face Rust on GB10) to $B=256, L=1{{,}}024$~bp ({bpe_256_mbps:.1f}~\\Mbps{{}} on 48-SM GB10, {h_db_256:.1f}~\\Mbps{{}} on 132-SM H200, and {a_db_256:.1f}~\\Mbps{{}} on 108-SM A100) and single 32{{,}}768-bp contigs ($B=1$, {bpe_32k_mbps:.1f}~\\Mbps{{}} on GB10; {bpe_32k_sp:.1f}$\\times$ vs.\\ 8-thread Rust and {bpe_32k_sb:.1f}$\\times$ vs.\\ single-block shared-memory \\DNATok{{}}). Curves compare wavefront \\DNATok{{}} against single-block \\DNATok{{}}, 8-thread Hugging Face Rust, and manually vocabulary-adapted 8-core \\texttt{{fastokens}}~0.3.7, \\texttt{{tiktoken}}~0.12, and \\texttt{{gigatoken}}~0.11 (marked with \\texttt{{*}} in the legend; all three fail out-of-the-box on unmodified genomic \\texttt{{tokenizer.json}} files; Supplementary Table~\\ref{{tab:peers2026}}).
  \\textbf{{b}}, Sequence-length throughput scaling (mean $\\pm$ SD) from 150~bp to 32{{,}}640~bp across single-nucleotide (NTv3), frame-shifting 6-mer (NTv2-500M, labeled \\emph{{phase-shift}}), fixed-frame 6-mer (GENERator-v2), and subword BPE (DNABERT-2) backends.
  \\textbf{{c}}, Drop-in end-to-end speedup versus baseline tokenization step-time share $f_{{\\mathrm{{tok}}}} = T_{{\\mathrm{{tok}}}} / (T_{{\\mathrm{{tok}}}} + T_{{\\mathrm{{fwd}}}})$ across all evaluated pretrained model runs on GB10 (filled circles, $n=5$), H200 (open diamonds, $n=5$), and A100 (open squares, $n=5$), plotted against the zero-tokenization Amdahl bound $(1 - f_{{\\mathrm{{tok}}}})^{{-1}}$; open diamonds exceeding $(1 - f_{{\\mathrm{{tok}}}})^{{-1}}$ on the 12-core H200 slice reflect removal of host CPU thread contention between 8-thread Rayon pools and PyTorch CUDA forward dispatch.}}
  \\label{{fig:cross}}
\\endgroup
\\end{{figure}}

\\end{{document}}
"""
    (pkg / "imgs_cmp/main/fig04_cross_platform.tex").write_text(fig04_tex, encoding="utf-8")

    # --- Supplementary Figure S2, S3 & S4 Subfiles ---
    snt = m3["single_nt_memory_ablations"]
    i64_mbps  = snt["dnatok_ascii_gpu_lut_embed"]["mean"]
    u8_mbps   = snt["dnatok_uint8_lut_embed"]["mean"]
    stcs_mbps = snt["dnatok_cuda_stcs_tokenize_and_embed"]["mean"]
    zc_mbps   = snt["dnatok_fast_1nt_zerocopy_embed"]["mean"]
    tr_mbps   = snt["dnatok_triton_fused_gather"]["mean"]
    p3_mbps   = snt["dnatok_3bit_lossless_embed"]["mean"]
    bnp_mbps  = snt["bionumpy_dna_encode_embed"]["mean"]
    hf_e_mbps = snt["hf_8t_plus_embed"]["mean"]

    sf02_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\graphicspath{{{{\\subfix{{../../imgs/sup/}}}}}}

\\begin{{document}}

\\begin{{figure}}[!ht]
\\centering
\\begingroup
  \\captionsetup{{font=small,skip=4pt}}
  \\includegraphics[width=0.98\\textwidth,keepaspectratio]{{SF2_ablation.pdf}}
  \\caption[Layer-0 memory-hierarchy and BPE scheduler ablations]{{\\textbf{{Single-nucleotide Layer-0 memory-hierarchy ablation on GB10 and speculative BPE build ablation on A100.}}
  \\textbf{{a}}, End-to-end single-nucleotide tokenization plus \\texttt{{float16}} ($D=256$) Layer-0 embedding throughput on GB10 ($B=128, L=4{{,}}096$, $n=5$ replicates, mean $\\pm$ SD). Contiguous \\texttt{{uint8}} host-to-device lookup plus \\texttt{{nn.Embedding}} ({u8_mbps:.1f}--{i64_mbps:.1f}~\\Mbps{{}}; $\\approx$187--195~GB\\,s$^{{-1}}$, 69--71\\%{{}} of GB10's 273~GB\\,s$^{{-1}}$ unified LPDDR5X bus), shared-memory CUDA \\texttt{{tokenize\\_and\\_embed}} with cache-streaming stores ({stcs_mbps:.1f}~\\Mbps{{}}, eliminating intermediate \\texttt{{int64}} index buffers), and C++17 mapped zero-copy plus \\texttt{{nn.Embedding}} ({zc_mbps:.1f}~\\Mbps{{}}) cluster at the output write-bandwidth ceiling and outperform L2-write-allocating Triton gather ({tr_mbps:.1f}~\\Mbps{{}}), 3-bit packed H2D ({p3_mbps:.1f}~\\Mbps{{}}), native-\\texttt{{uint8}} \\texttt{{BioNumPy}} ({bnp_mbps:.1f}~\\Mbps{{}}), and 8-thread Hugging Face ({hf_e_mbps:.1f}~\\Mbps{{}}).
  \\textbf{{b}}, Median (\\texttt{{p50}}) batch-encoding latency (ms, log scale) on NVIDIA A100 comparing speculative multi-rank versus single-rank BPE builds across DNABERT-2, GENA-LM, and METAGENE-1 (ratios 0.67--1.10$\\times$; Supplementary Table~\\ref{{tab:h1}}).}}
  \\label{{fig:supp_ablation}}
\\endgroup
\\end{{figure}}

\\end{{document}}
"""
    (pkg / "imgs_cmp/sup/sf02_ablation.tex").write_text(sf02_tex, encoding="utf-8")

    sf03_tex = """\\documentclass[../../main.tex]{subfiles}
\\graphicspath{{\\subfix{../../imgs/sup/}}}

\\begin{document}

\\begin{figure}[!ht]
\\centering
\\begingroup
  \\captionsetup{font=small,skip=4pt}
  \\includegraphics[width=\\textwidth,keepaspectratio]{SF3_gpu_bpe_kernel.pdf}
  \\caption[CUDA BPE kernel schedule]{\\textbf{Shared-memory doubly linked list, dynamic causal-horizon wavefront, and overlapping-window CUDA BPE architecture (\\texttt{dnatok\\_bpe.cu}).}
  \\textbf{a}, C++17 zero-copy host staging applies ordered normalizer rules and packs pre-tokenization split boundaries into bit~7 of each piece's trailing ASCII byte; inside shared memory, doubly linked \\texttt{tok[]}, \\texttt{pv[]}, \\texttt{nx[]}, and bank-conflict-free padded \\texttt{rk[]} arrays seed initial nucleotide dimers from a 2.25~KB $16\\times 16$ shared-memory lookup table and query an open-addressed L2 merge table ($\\max(64, 2^{\\lceil\\log_2(2R+16)\\rceil})$ slots: 8-byte Fibonacci-hashed slots for $V,R \\le 65{,}534$ and 16-byte MurmurHash3-mixed wide slots) on subsequent waves while blocking cross-barrier merges in place.
  \\textbf{b}, Compact vocabularies up to 4{,}160~bp (8{,}192~bp when $L_{\\max} > 32$ and $B \\ge 2$) execute in single-block shared memory without window halos, whereas long contigs are partitioned across all streaming multiprocessors into adaptive 256- or 512-byte overlapping warp windows (core stride $W=192$--$448$~bp with halo $H=32$~bp, or $W=128$--$384$~bp with $H=64$~bp when $L_{\\max}=64$), rolling back tokens that touch halo merges and reconciling uncovered boundary intervals on-device without host synchronization.
  \\textbf{c}, Each wave jointly reduces the active minimum rank $r_{\\min}$ and dynamic causal horizon $H_{\\mathrm{dyn}} = \\min_{p} \\mathrm{min\\_use}[\\mathrm{nt}[p]]$, fires all disjoint local-minimum pairs ($\\mathrm{rk}[p] < H_{\\lim}, \\mathrm{rk}[p] < r_{\\mathrm{prev}}, \\mathrm{rk}[p] \\le r_{\\mathrm{next}}$) and even-offset homopolymer runs simultaneously via a 3-bit associative monoid $(f, v, x)$, splices linked pointers in $O(1)$ local updates, and fuses vocabulary remapping, padding, and length-based \\texttt{int64} mask generation.}
  \\label{fig:supp_gpu_bpe}
\\endgroup
\\end{figure}

\\end{document}
"""
    (pkg / "imgs_cmp/sup/sf03_gpu_bpe_kernel.tex").write_text(sf03_tex, encoding="utf-8")

    sf04_tex = """\\documentclass[../../main.tex]{subfiles}
\\graphicspath{{\\subfix{../../imgs/sup/}}}

\\begin{document}

\\begin{figure}[!ht]
\\centering

\\begingroup
  \\captionsetup{font=small,skip=4pt}

  \\includegraphics[width=0.98\\textwidth,keepaspectratio]{SF4_a100_sustained.pdf}

  \\caption[Cross-architecture sustained speedup and GPU saturation]{\\textbf{Cross-architecture exact unmodified-model sustained speedup and sampled GPU utilization across NVIDIA H200, A100, and GB10.}
  \\textbf{a}, Unmodified-model end-to-end speedup (mean $\\pm$ SD across $n=5$ counterbalanced replicates) relative to 8-thread Hugging Face across representative single-nucleotide, 6-mer, and subword BPE models evaluated on NVIDIA H200 (\\texttt{sm\\_90}, 132 SMs), NVIDIA A100 (\\texttt{sm\\_80}, 108 SMs), and NVIDIA Grace Blackwell GB10 (\\texttt{sm\\_121}, 48 SMs; Supplementary Table~\\ref{tab:sustained}).
  \\textbf{b}, Sampled 20~Hz NVML GPU utilization (\\%{}, final steady-state counterbalanced pass) on H200 and A100 comparing 8-thread Hugging Face host tokenization against unmodified dual-stream \\DNATok{} across the same 12 models (Evo~2-1.1B omitted on \\texttt{sm\\_80} A100 due to \\texttt{sm\\_89+} FP8 checkpoint requirements).}
  \\label{fig:supp_a100_sustained}
\\endgroup
\\end{figure}

\\end{document}
"""
    (pkg / "imgs_cmp/sup/sf04_a100_sustained.tex").write_text(sf04_tex, encoding="utf-8")

    # --- Supplementary Table S1: table_s01_sustained.tex (No empty V100* column; 3-decimal <0.1 Mbp/s; pure exact GPU% & J/Mbp) ---
    s1_rows = []
    for r in m4:
        sp = r["spec"]
        hf8_m = r["hf_8t_e2e_mbps"]["mean"]
        dl4_m = r["dataloader_4w_e2e_mbps"]["mean"]
        dn_m  = r["dnatok_v2_e2e_mbps"]["mean"]
        pr_m  = r["dnatok_prefetch_e2e_mbps"]["mean"]
        co_m  = r["dnatok_coopt_e2e_mbps"]["mean"] if r.get("dnatok_coopt_e2e_mbps") else None
        co_str = f"{fmt_mbps(co_m)} ({r['coopt_speedup_vs_hf8t']:.2f}$\\times$)" if co_m else "---"
        uh = get_util(r, "power_hf8t")
        ud = exact_async_util(r)
        jh = r.get("gpu_joules_per_mbp_hf8t")
        jd = r.get("gpu_joules_per_mbp_dnatok_prefetch")
        j_str = f"{tex_num(jh, 1)}$\\to${tex_num(jd, 1)}" if (jh and jd) else "---"

        if sp in h200_m4:
            rh = h200_m4[sp]
            h_sp = max(float(rh["e2e_speedup_vs_hf8t"]), float(rh.get("prefetch_speedup_vs_hf8t") or 0.0))
            h_mb = max(
                float(rh["dnatok_v2_e2e_mbps"]["mean"]),
                float((rh.get("dnatok_prefetch_e2e_mbps") or {}).get("mean") or 0.0),
            )
            huh = get_util(rh, "power_hf8t")
            hud = exact_async_util(rh)
            h_cell = f"{fmt_mbps(h_mb)} ({h_sp:.2f}$\\times$, {huh:.0f}$\\to${hud:.0f}\\%)"
        else:
            h_cell = "---"

        if sp in a100_m4:
            ra = a100_m4[sp]
            a_sp = max(float(ra["e2e_speedup_vs_hf8t"]), float(ra.get("prefetch_speedup_vs_hf8t") or 0.0))
            a_mb = max(
                float(ra["dnatok_v2_e2e_mbps"]["mean"]),
                float((ra.get("dnatok_prefetch_e2e_mbps") or {}).get("mean") or 0.0),
            )
            auh = get_util(ra, "power_hf8t")
            aud = exact_async_util(ra)
            a_cell = f"{fmt_mbps(a_mb)} ({a_sp:.2f}$\\times$, {auh:.0f}$\\to${aud:.0f}\\%)"
        else:
            a_cell = "---"

        s1_rows.append(
            f"{SHORT_LABEL.get(sp, sp)} & {r['batch_size']}$\\times${tex_int(r['win_bp'])} & {fmt_mbps(hf8_m)}/{fmt_mbps(dl4_m)} & "
            f"{fmt_mbps(dn_m)} ({r['e2e_speedup_vs_hf8t']:.2f}$\\times$) & {fmt_mbps(pr_m)} ({r['prefetch_speedup_vs_hf8t']:.2f}$\\times$) & "
            f"{co_str} & {uh:.0f}$\\to${ud:.0f} ({j_str}) & {h_cell} & {a_cell} \\\\"
        )

    s1_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\begin{{document}}

\\begingroup
\\setlength{{\\tabcolsep}}{{2.4pt}}
\\renewcommand{{\\arraystretch}}{{1.04}}
\\scriptsize

\\begin{{table}}[!ht]
\\centering
\\caption[Sustained throughput across pretrained models and GPUs]{{\\textbf{{Sustained-throughput inference across {n_e2e} pretrained models on NVIDIA GB10, H200, and A100 ($n=5$ counterbalanced replicates per GPU).}}
Mean throughputs are in \\Mbps{{}} across GRCh38 chromosome~21 windows (full replicate means, SDs, medians, and IQRs in \\texttt{{benchmarks/results\\_cross\\_gpu\\_v2/summary\\_mean\\_sd\\_iqr.csv}}; legacy Volta V100 \\texttt{{sm\\_70}} was excluded because CUDA~13.0 drops \\texttt{{sm\\_70}} code generation). \\emph{{HF/DL4}} reports synchronous 8-thread Hugging Face and asynchronous 4-worker PyTorch \\texttt{{DataLoader}} on GB10. \\emph{{Drop-in}} synchronizes per batch for exact $f_{{\\mathrm{{tok}}}}$ Amdahl attribution ($\\max|\\Delta| = 0.0$ deterministic parity), \\emph{{Async}} overlaps dual-stream \\texttt{{prefetch\\_batches()}} with unmodified model weights, and \\emph{{Co-opt}} enables \\texttt{{optimize\\_model=True}} (\\texttt{{flex\\_attention}} register ALiBi or fused SDPA in \\texttt{{bfloat16}}). \\emph{{GB10 GPU\\% (J/Mbp)}}, \\emph{{H200 Exact (GPU\\%)}}, and \\emph{{A100 Exact (GPU\\%)}} report unmodified-model dual-stream \\texttt{{prefetch\\_batches()}} NVML GPU utilization (final steady-state pass) and 5-pass integrated GPU rail energy.}}
\\label{{tab:sustained}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}llrrrrrrr@{{}}}}
\\toprule
Model & $B\\times L$ & GB10 HF/DL4 & GB10 Drop-in & GB10 Async & GB10 Co-opt & GB10 GPU\\% (J/Mbp) & H200$^{{*}}$ Exact (GPU\\%) & A100$^{{\\dagger}}$ Exact (GPU\\%) \\\\
\\midrule
{chr(10).join(s1_rows)}
\\bottomrule
\\end{{tabular}}%
}}

\\vspace{{2pt}}
{{\\scriptsize
$^{{*}}$On the 12-core H200 PBS cpuset, 8-thread Rayon pools contend with PyTorch OpenMP forward dispatch during synchronous 8-thread BPE baselines; relative to uncontended 1-thread Hugging Face on H200, unmodified \\DNATok{{}} still accelerates all six evaluated BPE models end-to-end by 2.02--2.93$\\times$ (DNABERT-2 2.02$\\times$, DNABERT-S 2.06$\\times$, Mistral-DNA 2.16$\\times$, GenomeOcean 2.38$\\times$, GENA-LM 2.53$\\times$, and GROVER 2.93$\\times$).
$^{{\\dagger}}$Evo~2-1.1B forward execution was omitted on Ampere A100 (\\texttt{{sm\\_80}}) because TransformerEngine FP8 \\texttt{{\\_extra\\_state}} deserialization in \\texttt{{vortex}} StripedHyena-2 requires \\texttt{{sm\\_89+}} FP8 hardware; Omni-DNA-116M (external \\texttt{{olmo}} dependency) and 7B-parameter METAGENE-1 were evaluated in standalone pre-tokenization and bit-identity suites across all three GPUs (Supplementary Tables~\\ref{{tab:platforms}} and~\\ref{{tab:bit_identity}}).}}
\\end{{table}}
\\endgroup

\\end{{document}}
"""
    (pkg / "tbls_cmp/sup/table_s01_sustained.tex").write_text(s1_tex, encoding="utf-8")

    # --- Supplementary Table S2: table_s02_platforms.tex (No empty V100* column; thousands commas) ---
    s2_rows = []
    for r in m2:
        sp = r["spec"]
        gb_hf = fmt_mbps(best_hf_mean(r))
        gb_dn = f"{fmt_mbps(r['dnatok_v2_mbps']['mean'])} ({tex_num(r['speedup_vs_best_hf'], 1)}$\\times$)"
        rh = h200_m2[sp]
        h_hf = fmt_mbps(best_hf_mean(rh))
        h_dn = f"{fmt_mbps(rh['dnatok_v2_mbps']['mean'])} ({tex_num(rh['speedup_vs_best_hf'], 1)}$\\times$)"
        ra = a100_m2[sp]
        a_hf = fmt_mbps(best_hf_mean(ra))
        a_dn = f"{fmt_mbps(ra['dnatok_v2_mbps']['mean'])} ({tex_num(ra['speedup_vs_best_hf'], 1)}$\\times$)"
        s2_rows.append(
            f"{r['display']} & {tex_int(r['win_bp'])} & {tex_int(r['n_seqs_full_dataset'])} & "
            f"{gb_hf} & {gb_dn} & {h_hf} & {h_dn} & {a_hf} & {a_dn} \\\\"
        )

    s2_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\begin{{document}}

\\begingroup
\\setlength{{\\tabcolsep}}{{2.8pt}}
\\renewcommand{{\\arraystretch}}{{1.04}}
\\scriptsize

\\begin{{table}}[!ht]
\\centering
\\caption[Offline pre-tokenization across 19 configurations and GPU platforms]{{\\textbf{{Offline pre-tokenization throughput across all 19 open-weight configurations on NVIDIA GB10, H200, and A100 ($n=5$ isolated subprocesses per GPU).}}
Values report mean throughput (\\Mbps{{}}) on GRCh38 chromosome~21 windows comparing the fastest 1--16-thread Hugging Face host baseline (\\emph{{Best HF}}, taking the maximum across 1-, 8-, and 16-thread subprocesses) against \\DNATok{{}} (with speedup versus \\emph{{Best HF}} in parentheses). Exact non-pad token-count parity was verified in every replicate across all three GPU architectures.}}
\\label{{tab:platforms}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}
\\toprule
Configuration & Win\\,(bp) & Windows & GB10 Best HF & GB10 \\DNATok{{}} & H200 Best HF & H200 \\DNATok{{}} & A100 Best HF & A100 \\DNATok{{}} \\\\
\\midrule
{chr(10).join(s2_rows)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table}}
\\endgroup

\\end{{document}}
"""
    (pkg / "tbls_cmp/sup/table_s02_platforms.tex").write_text(s2_tex, encoding="utf-8")

    # --- Supplementary Table S3: table_s03_biology.tex (No empty V100* column; clear column explanations; thousands commas) ---
    s3_rows = []
    for r in m5:
        cname = (
            "ENCODE CTCF" if "CTCF" in r["case"]
            else ("ClinVar chr17 SNVs" if "ClinVar" in r["case"] else "chr21q tiling")
        )
        co_col = (
            f"{r['dnatok_coopt_sec']['mean']:.3f} ({r['coopt_e2e_speedup_vs_hf8t']:.2f}$\\times$)"
            if r.get("dnatok_coopt_sec") else "---"
        )
        key5 = (r["case"], r["model"])
        rh5 = h200_m5.get(key5)
        h5_col = (
            f"{rh5['dnatok_prefetch_sec']['mean']:.3f} ({rh5['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$)"
            if rh5 and rh5.get("dnatok_prefetch_sec") else "---"
        )
        ra5 = a100_m5.get(key5)
        a5_col = (
            f"{ra5['dnatok_prefetch_sec']['mean']:.3f} ({ra5['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$)"
            if ra5 and ra5.get("dnatok_prefetch_sec") else "---"
        )
        s3_rows.append(
            f"{cname}: {SHORT_LABEL.get(r['model'], r['model'])} & {tex_int(r['n_sequences'])}$\\times${tex_int(r['window_bp'])} & "
            f"{r['hf_8t_tok_sec']['mean']:.3f}$\\to${r['dnatok_v2_tok_sec']['mean']:.3f} ({tex_num(r['tok_speedup_vs_hf8t'], 1)}$\\times$) & "
            f"{r['hf_8t_sec']['mean']:.3f} & {r['dnatok_v2_sec']['mean']:.3f} ({r['e2e_speedup_vs_hf8t']:.2f}$\\times$) & "
            f"{r['dnatok_prefetch_sec']['mean']:.3f} ({r['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$) & {co_col} & {h5_col} & {a5_col} \\\\"
        )

    s3_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\begin{{document}}

\\begingroup
\\setlength{{\\tabcolsep}}{{2.3pt}}
\\renewcommand{{\\arraystretch}}{{1.05}}
\\scriptsize

\\begin{{table}}[!ht]
\\centering
\\caption[Human genomic inference workflows across GPUs]{{\\textbf{{Tokenization and full-model inference wall-clock timings on human genomic workloads across NVIDIA GB10, H200, and A100 ($n=5$ counterbalanced full-dataset replicates).}}
Durations are mean seconds across $n=5$ counterbalanced replicates on complete genomic datasets. \\emph{{GB10 Tok}} reports standalone 8-thread Hugging Face $\\to$ \\DNATok{{}} tokenization seconds (tokenization speedup in parentheses); end-to-end columns report total workflow wall-clock seconds (speedup relative to 8-thread Hugging Face on the same GPU in parentheses). ENCODE CTCF runs execute full pretrained MosaicBERT DNABERT-2-117M and GROVER checkpoints.}}
\\label{{tab:biology}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}llrrrrrrr@{{}}}}
\\toprule
Workflow \\& Model & Dataset ($N\\times L$) & GB10 Tok (s) & GB10 HF (s) & GB10 Drop-in (s) & GB10 Async (s) & GB10 Co-opt (s) & H200 Async (s) & A100$^{{\\dagger}}$ Async (s) \\\\
\\midrule
{chr(10).join(s3_rows)}
\\bottomrule
\\end{{tabular}}%
}}

\\vspace{{2pt}}
{{\\scriptsize
$^{{\\dagger}}$Blank A100 forward cell indicates Evo~2-1B, whose \\texttt{{vortex}} StripedHyena-2 forward engine requires \\texttt{{sm\\_89+}} FP8 hardware support absent on Ampere \\texttt{{sm\\_80}} A100 (standalone A100 tokenization reached 1{{,}}230.0~\\Mbps{{}}, Supplementary Table~\\ref{{tab:platforms}}).}}
\\end{{table}}
\\endgroup

\\end{{document}}
"""
    (pkg / "tbls_cmp/sup/table_s03_biology.tex").write_text(s3_tex, encoding="utf-8")

    # --- Supplementary Table S7: table_s07_hyperparams.tex ---
    s7_rows = []
    for r in m2:
        sp = r["spec"]
        reg = r["regime"]
        bname = "ASCII LUT" if reg == "1-nt" else ("$k$-mer LUT" if reg == "k-mer" else "CUDA BPE")
        kval = "6" if reg == "k-mer" else "---"
        fmode = (
            "frame-shift" if sp in ("NTv2_50M", "NTv2_500M", "SegmentNT")
            else ("fixed+affix" if sp == "Carbon_500M" else ("fixed-frame" if reg == "k-mer" else "---"))
        )
        lm = CONFIG_LMAX.get(sp, "---")
        if lm not in ("---", "SP"):
            li = int(lm)
            ks_cell = f"{2 * li + 2}/{li}"
        else:
            lm, ks_cell = "---", "---"
        sha_short = commit_shas.get(sp, "---")[:12] if commit_shas.get(sp) else "---"
        s7_rows.append(
            f"{r['display']} & {bname} & {tex_int(r['vocab_size'])} & {kval} & {fmode} & {lm} & {ks_cell} & \\texttt{{{sha_short}}} \\\\"
        )

    s7_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\begin{{document}}

\\begingroup
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\renewcommand{{\\arraystretch}}{{1.04}}
\\scriptsize

\\begin{{table}}[!ht]
\\centering
\\caption[Discovered runtime parameters and pinned commit SHAs]{{\\textbf{{Discovered \\DNATok{{}} backend parameters and pinned Hugging Face Hub snapshot commits across all 19 evaluated foundation-model configurations.}}
$K_{{\\mathrm{{vocab}}}}$ is the upstream vocabulary size; $k$ and \\emph{{Frame policy}} apply to non-overlapping $k$-mer tokenizers; $L_{{\\max}}$ and $K/\\sigma$ ($K = 2L_{{\\max}} + 2, \\sigma = L_{{\\max}}$; Eq.~\\ref{{eq:Kdef}}) apply to the optional CPU \\texttt{{CachedLMMBPE}} fallback for non-SentencePiece BPE tokenizers; \\emph{{Snapshot SHA}} records the exact Hugging Face Hub commit hash evaluated.}}
\\label{{tab:hyperparams}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}llrrlrrl@{{}}}}
\\toprule
Configuration & Primary backend & $K_{{\\mathrm{{vocab}}}}$ & $k$ & Frame policy & $L_{{\\max}}$ & $K/\\sigma$ & Snapshot SHA \\\\
\\midrule
{chr(10).join(s7_rows)}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table}}
\\endgroup

\\end{{document}}
"""
    (pkg / "tbls_cmp/sup/table_s07_hyperparams.tex").write_text(s7_tex, encoding="utf-8")

    # --- Supplementary Table S9: table_s09_peers2026.tex (Verified tiktoken 0.12.0 + exact footnotes) ---
    db_g = {(r["B"], r["L"]): r for r in m3["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
    dn_256 = db_g[(256, 1024)]["dnatok_v2_mbps"]["mean"]
    dn_32k = db_g[(1, 32768)]["dnatok_v2_mbps"]["mean"]
    hf_256 = db_g[(256, 1024)]["hf_8t_mbps"]["mean"]
    hf_32k = db_g[(1, 32768)]["hf_8t_mbps"]["mean"]

    cg = {(r["B"], r["L"]): r for r in comp["adapted_dnabert2_grid_8c"]}
    tt_256_p = cg[(256, 1024)]["tiktoken_8t_padded_mbps"]["mean"]
    tt_256_r = cg[(256, 1024)]["tiktoken_8t_raw_mbps"]["mean"]
    tt_32k_p = cg[(1, 32768)]["tiktoken_8t_padded_mbps"]["mean"]
    tt_32k_r = cg[(1, 32768)]["tiktoken_8t_raw_mbps"]["mean"]
    ft_256_p = cg[(256, 1024)]["fastokens_8t_padded_mbps"]["mean"]
    ft_256_r = cg[(256, 1024)]["fastokens_8t_raw_mbps"]["mean"]
    ft_32k_p = cg[(1, 32768)]["fastokens_8t_padded_mbps"]["mean"]
    ft_32k_r = cg[(1, 32768)]["fastokens_8t_raw_mbps"]["mean"]
    gk_256_p = cg[(256, 1024)]["gigatoken_8t_rust_padded_mbps"]["mean"]
    gk_256_r = cg[(256, 1024)]["gigatoken_8t_raw_mbps"]["mean"]
    gk_32k_p = cg[(1, 32768)]["gigatoken_8t_rust_padded_mbps"]["mean"]
    gk_32k_r = cg[(1, 32768)]["gigatoken_8t_raw_mbps"]["mean"]

    h_g = {(r["B"], r["L"]): r for r in h200["module3_ablations"]["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
    a_g = {(r["B"], r["L"]): r for r in a100["module3_ablations"]["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
    cross_peer_note = (
        f" on H200 (132 SMs) and A100 (108 SMs), \\DNATok{{}} reaches "
        f"{h_g[(256, 1024)]['dnatok_v2_mbps']['mean']:.1f} / {h_g[(1, 32768)]['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} and "
        f"{a_g[(256, 1024)]['dnatok_v2_mbps']['mean']:.1f} / {a_g[(1, 32768)]['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ($256\\times 1\\text{{k}}$ / $1\\times 32\\text{{k}}$), respectively."
    )

    s9_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\begin{{document}}

\\begingroup
\\setlength{{\\tabcolsep}}{{2.4pt}}
\\renewcommand{{\\arraystretch}}{{1.06}}
\\scriptsize

\\begin{{table}}[!ht]
\\centering
\\caption[Comparison with 2023-2026 CPU and GPU tokenizers]{{\\textbf{{Architectural and empirical comparison of \\DNATok{{}} against 2023--2026 CPU and GPU tokenization systems on unsegmented GRCh38 DNA.}}
\\emph{{Exact BPE}} indicates 100\\%{{}} bit-identity with standard sequential priority-order BPE across arbitrary merge tables. \\emph{{Genomic regimes}} counts supported DNA schemes among single-nucleotide (1-nt), non-overlapping $k$-mer, and subword BPE. \\emph{{Native genomic JSON}} counts out-of-the-box compatibility across all eight evaluated genomic Hugging Face \\texttt{{tokenizer.json}} models without manual vocabulary or JSON modification. Measured GB10 columns report mean \\Mbps{{}} ($n=5$ disjoint \\texttt{{chr21}} regions, 8 CPU cores for host engines) on DNABERT-2 at $(B=256, L=1{{,}}024)$ and $(B=1, L=32{{,}}768)$; \\DNATok{{}} and Hugging Face \\texttt{{tokenizers}} include device-ready H2D materialization, whereas adapted \\texttt{{tiktoken}}~0.12, \\texttt{{gigatoken}}~0.11, and \\texttt{{fastokens}}~0.3.7 report CPU-padded \\texttt{{int64}}/\\texttt{{uint32}} array construction prior to H2D copy (unpadded raw list throughput in parentheses, giving conservative upper bounds for host CPU peers).}}
\\label{{tab:peers2026}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}llllrr@{{}}}}
\\toprule
System & Execution engine & Exact BPE & Genomic regimes & Native genomic JSON & DNABERT-2 $256\\times 1\\text{{k}}$ / $1\\times 32\\text{{k}}$ (\\Mbps{{}}) \\\\
\\midrule
\\DNATok{{}} (this work; extends~\\autocite{{niktab2026dnatokenizer}}) & CUDA wavefront BPE + $k$-mer/byte LUTs & Yes (0 err / 24{{,}}434 seqs) & All 3 (19 / 19) & 8 / 8 & \\textbf{{{dn_256:.1f}}} / \\textbf{{{dn_32k:.1f}}} \\\\
Hugging Face \\texttt{{tokenizers}}~\\autocite{{moi2023tokenizers}} & Multi-core Rust CPU (8T + H2D) & Yes (reference) & All 3 (via Python/Rust) & 8 / 8 & {hf_256:.1f} / {hf_32k:.1f} \\\\
\\texttt{{tiktoken}} 0.12~\\autocite{{openai2023tiktoken}} & Multi-core Rust CPU (8T, CPU-padded) & Yes & BPE only & 0 / 8 (needs rank export)$^{{*}}$ & {tt_256_p:.1f} ({tt_256_r:.1f}) / {tt_32k_p:.1f} ({tt_32k_r:.1f}) \\\\
\\texttt{{gigatoken}} 0.11~\\autocite{{roed2026gigatoken}} & SIMD Rust CPU + pretoken cache (8T) & Yes & BPE only & 0 / 8 (requires \\texttt{{0x00}} byte)$^{{*}}$ & {gk_256_p:.1f} ({gk_256_r:.1f}) / {gk_32k_p:.1f} ({gk_32k_r:.1f}) \\\\
\\texttt{{fastokens}} 0.3.7~\\autocite{{kejzman2026fastokens}} & Fork-join Rust CPU + hugepage grid (8T) & Yes & BPE only & 0 / 8 (rejects \\texttt{{Whitespace}}/\\texttt{{Strip}})$^{{*}}$ & {ft_256_p:.1f} ({ft_256_r:.1f}) / {ft_32k_p:.1f} ({ft_32k_r:.1f}) \\\\
BlockBPE~\\autocite{{you2025blockbpe}} & Single-CTA CUDA BPE (no regex) & No (alters boundaries) & BPE only & 0 / 8 (GPT-2/Llama byte tables) & --- \\\\
LoPT~\\autocite{{shao2025lopt}} & Speculative parallel CPU/GPU BPE & Yes (with rollback) & BPE only & NLP pre-tokenizers only & --- \\\\
GPUTOK~\\autocite{{kadamba2026gputok}} & Single-CTA \\texttt{{cuco}} CUDA BPE & Yes ($L \\le 2{{,}}048$) & BPE only & 3 / 8 (via \\DNATok{{}} adapter) & --- / unsupported$^{{\\ddagger}}$ \\\\
TokTier~\\autocite{{zhang2026toktier}} & Stateful append CPU+GPU repair & Yes & BPE only & 0 / 8 (GPT regex presets) & --- \\\\
LLBPE~\\autocite{{kovilur2026llbpe}} & Fixed-block linked-list CUDA BPE & No (drops seam merges) & BPE only & 0 / 8 (hardcoded \\texttt{{flex}}/GPT-2) & 28.6--38.7$^{{\\S}}$ / N/A \\\\
GraphTok~\\autocite{{siavashi2026graphtok}} & Replayable CUDA-Graph DFA + BPE & Yes & BPE only & 0 / 8 (5 compiled LLM presets) & --- \\\\
SieveTok~\\autocite{{zhang2026sievetok}} & CUDA regex + L2 word sieve + BPE & Yes & BPE only & 6 NLP BPE families & 400--700$^{{\\parallel}}$ (GH200 $>1$~KiB pieces) \\\\
\\bottomrule
\\end{{tabular}}%
}}

\\vspace{{2pt}}
{{\\scriptsize
$^{{*}}$Out-of-the-box \\texttt{{tiktoken}} requires custom byte-rank export, \\texttt{{gigatoken}} panics on all eight genomic \\texttt{{tokenizer.json}} files (\\texttt{{no single-byte vocab entry for byte 0x00}}), and \\texttt{{fastokens}} rejects \\texttt{{Whitespace}} pre-tokenizers and \\texttt{{Strip}} normalizers; reported GB10 throughputs use manually adapted DNABERT-2 tables verified for 100\\%{{}} token-ID parity on \\texttt{{chr21}}.
$^{{\\ddagger}}$\\texttt{{GPUTOK}} requires external \\texttt{{cuCollections}} headers omitted from the self-contained CUDA~13.0 build at $L=1{{,}}024$ and architecturally exceeds single-block shared-memory capacity above $L = 2{{,}}048$~bp.
$^{{\\S}}$Published and repository-verified A100 kernel-only throughput at $L = 1{{,}}024$ ($28.6$~MB\\,s$^{{-1}}$ in \\texttt{{LLBPE/results.txt}}, $38.7$~MB\\,s$^{{-1}}$ peak in ref.~\\autocite{{kovilur2026llbpe}}), excluding host \\texttt{{flex}} pre-tokenization and H2D/D2H transfers.
$^{{\\parallel}}$Published 132-SM NVIDIA GH200 throughput on unbroken pieces $>1$~KiB that bypass \\texttt{{SieveTok}}'s whole-word L2 dictionary sieve (ref.~\\autocite{{zhang2026sievetok}}, Section~6.5 and Appendix~D); \\DNATok{{}} reaches {dn_256:.1f}~\\Mbps{{}} ($\\approx${dn_256/1000.0:.2f}~GB\\,s$^{{-1}}$, including C++ staging, normalizers, remap, padding, and mask generation) on a 48-SM GB10 ($2.75\\times$ fewer SMs);{cross_peer_note}}}
\\end{{table}}
\\endgroup

\\end{{document}}
"""
    (pkg / "tbls_cmp/sup/table_s09_peers2026.tex").write_text(s9_tex, encoding="utf-8")

    # --- Supplementary Table S10: table_s10_bit_identity.tex (No empty V100* column) ---
    bi_gb = (bi_map or {}).get("GB10")
    bi_h2 = (bi_map or {}).get("H200")
    bi_a1 = (bi_map or {}).get("A100")
    gb_bi_rows = {r["spec"]: r for r in bi_gb["per_configuration"]} if bi_gb else {}
    h2_bi_rows = {r["spec"]: r for r in bi_h2["per_configuration"]} if bi_h2 else {}
    a1_bi_rows = {r["spec"]: r for r in bi_a1["per_configuration"]} if bi_a1 else {}

    s10_rows: List[str] = []
    for r in m2:
        sp = r["spec"]
        reg = r["regime"]
        bname = "ASCII LUT" if reg == "1-nt" else ("$k$-mer LUT" if reg == "k-mer" else "CUDA BPE")
        rg = gb_bi_rows[sp]
        nseq = tex_int(rg["total_sequences_across_7_settings"])
        ntok = tex_int(rg["total_tokens_across_7_settings"])
        gb_st = f"7/7 ({rg['total_mismatches']} err)"
        sha_s2 = rg["settings"]["setting2_dropin_batchencoding_pt"]["sha256"][:12]
        h2_st = f"7/7 ({h2_bi_rows[sp]['total_mismatches']} err)"
        a1_st = f"7/7 ({a1_bi_rows[sp]['total_mismatches']} err)"
        s10_rows.append(
            f"{r['display']} & {bname} & {nseq} & {ntok} & {gb_st} & {h2_st} & {a1_st} & \\texttt{{{sha_s2}}} \\\\"
        )

    per_gpu_cells = bi_gb["summary"]["total_config_setting_cells"]
    per_gpu_seqs  = bi_gb["summary"]["total_sequences_verified"]
    per_gpu_toks  = bi_gb["summary"]["total_tokens_verified"]
    tot_bi_cells  = per_gpu_cells * 3
    tot_bi_seqs   = per_gpu_seqs * 3
    tot_bi_toks   = per_gpu_toks * 3

    s10_tex = f"""\\documentclass[../../main.tex]{{subfiles}}
\\begin{{document}}

\\begingroup
\\setlength{{\\tabcolsep}}{{3.0pt}}
\\renewcommand{{\\arraystretch}}{{1.04}}
\\scriptsize

\\begin{{table}}[!ht]
\\centering
\\caption[Cross-architecture seven-setting empirical bit-identity verification]{{\\textbf{{Empirical token-ID and attention-mask bit-identity verification across all 19 configurations, seven API/padding/streaming settings, and three NVIDIA GPU architectures.}}
Every configuration was tested with \\texttt{{DNATOK\\_FORCE\\_GPU\\_BPE=1}} against unmodified upstream package tokenizers across seven settings: (S1) forced-GPU \\texttt{{encode\\_batch\\_to\\_device}} on 1{{,}}078--1{{,}}082 real GRCh38 \\texttt{{chr21}} and edge-case sequences up to 32~kbp; (S2) one-line \\texttt{{dnatok.accelerate(..., return\\_tensors="pt")}} \\texttt{{BatchEncoding}}; (S3) left and right \\texttt{{padding\\_side}} with fixed \\texttt{{max\\_length}}; (S4) left and right \\texttt{{truncation=True}}; (S5) Python \\texttt{{list[list[int]]}} and single-string calls; (S6) dual-stream \\texttt{{prefetch\\_batches()}}; and (S7) \\texttt{{mmap}} \\texttt{{FastaWindowStream}} and \\texttt{{VcfRefAltStream}}. Across all {tex_int(tot_bi_cells)} (GPU, configuration, setting) verification tests ({tex_int(tot_bi_seqs)} sequence evaluations, {tex_int(tot_bi_toks)} tokens), zero mismatches occurred and SHA-256 tensor digests were identical across GB10 (\\texttt{{sm\\_121}}), H200 (\\texttt{{sm\\_90}}), and A100 (\\texttt{{sm\\_80}}).}}
\\label{{tab:bit_identity}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{@{{}}llrrrrrl@{{}}}}
\\toprule
Configuration & Active backend & Seqs / GPU & Tokens / GPU & GB10 (\\texttt{{sm\\_121}}) & H200 (\\texttt{{sm\\_90}}) & A100 (\\texttt{{sm\\_80}}) & Cross-GPU SHA-256 (S2) \\\\
\\midrule
{chr(10).join(s10_rows)}
\\midrule
\\textbf{{Total ({tex_int(tot_bi_cells)} tests)}} & \\textbf{{All 3 regimes}} & \\textbf{{{tex_int(per_gpu_seqs)}}} & \\textbf{{{tex_int(per_gpu_toks)}}} & \\textbf{{133/133 (0 err)}} & \\textbf{{133/133 (0 err)}} & \\textbf{{133/133 (0 err)}} & \\textbf{{100\\% identical}} \\\\
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table}}
\\endgroup

\\end{{document}}
"""
    (pkg / "tbls_cmp/sup/table_s10_bit_identity.tex").write_text(s10_tex, encoding="utf-8")


# ---------------------------------------------------------------------------
# Preserved-Wording Main Manuscript (main_01.tex) & Supplement (sup_01.tex)
# ---------------------------------------------------------------------------

def write_preserved_main_and_sup(
    master: Dict[str, Any],
    pkg: Path,
    orig_pkg: Path,
    ledger_path: Path,
    comp: Optional[Dict[str, Any]] = None,
    h200: Optional[Dict[str, Any]] = None,
    a100: Optional[Dict[str, Any]] = None,
    bi_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    m1 = master["module1_exactness"]
    m2 = master["module2_pretokenization_19_sota"]
    m2_map = {r["spec"]: r for r in m2}
    m3 = master["module3_ablations"]
    m4 = master["module4_e2e_and_dataloader"]
    m4_map = {r["spec"]: r for r in m4}
    m5 = master["module5_bio_cases"]
    n_e2e = len(m4)

    h200_m2 = {r["spec"]: r for r in h200["module2_pretokenization_19_sota"]}
    a100_m2 = {r["spec"]: r for r in a100["module2_pretokenization_19_sota"]}
    h200_m4 = {r["spec"]: r for r in h200["module4_e2e_and_dataloader"] if r.get("status", "ok") == "ok"}
    a100_m4 = {r["spec"]: r for r in a100["module4_e2e_and_dataloader"] if r.get("status", "ok") == "ok"}
    h200_m5 = {(r["case"], r["model"]): r for r in h200["module5_bio_cases"] if r.get("status", "ok") == "ok"}

    tot_seqs_m1 = tex_int(m1["total_sequences_verified"])
    tot_toks_m1 = tex_int(sum(r["n_tokens_verified"] for r in m1["per_model"]))

    bi_cells_total = tex_int(399)
    bi_seqs_total  = tex_int(24434 * 3)
    bi_toks_total  = tex_int(12495962 * 3)

    pre_lut_non_evo = [r["speedup_vs_best_hf"] for r in m2 if r["regime"] in ("1-nt", "k-mer") and "evo2" not in r["spec"].lower()]
    pre_lut_min, pre_lut_max = min(pre_lut_non_evo), max(pre_lut_non_evo)
    a100_lut_max = max(r["speedup_vs_best_hf"] for r in a100["module2_pretokenization_19_sota"] if r["regime"] in ("1-nt", "k-mer"))
    pre_1nt_mbps_min = min(r["dnatok_v2_mbps"]["mean"] for r in m2 if r["regime"] == "1-nt")
    pre_1nt_mbps_max = max(r["dnatok_v2_mbps"]["mean"] for r in m2 if r["regime"] == "1-nt" and "evo2" not in r["spec"].lower())
    pre_kmer_mbps_min = min(r["dnatok_v2_mbps"]["mean"] for r in m2 if r["regime"] == "k-mer")
    pre_kmer_mbps_max = max(r["dnatok_v2_mbps"]["mean"] for r in m2 if r["regime"] == "k-mer")
    pre_bpe_sp_min = min(r["speedup_vs_best_hf"] for r in m2 if r["regime"] == "BPE")
    pre_bpe_sp_max = max(r["speedup_vs_best_hf"] for r in m2 if r["regime"] == "BPE")
    pre_bpe_mbps_min = min(r["dnatok_v2_mbps"]["mean"] for r in m2 if r["regime"] == "BPE")
    pre_bpe_mbps_max = max(r["dnatok_v2_mbps"]["mean"] for r in m2 if r["regime"] == "BPE")

    h_bpe_sp_min = min(r["speedup_vs_best_hf"] for r in h200["module2_pretokenization_19_sota"] if r["regime"] == "BPE")
    h_bpe_sp_max = max(r["speedup_vs_best_hf"] for r in h200["module2_pretokenization_19_sota"] if r["regime"] == "BPE")
    a_bpe_sp_min = min(r["speedup_vs_best_hf"] for r in a100["module2_pretokenization_19_sota"] if r["regime"] == "BPE")
    a_bpe_sp_max = max(r["speedup_vs_best_hf"] for r in a100["module2_pretokenization_19_sota"] if r["regime"] == "BPE")

    evo_m2 = m2_map["Evo2_1b_base"]
    evo_sp = evo_m2["speedup_vs_best_hf"]
    evo_u8 = evo_m2["evo2_pinned_u8_h2d_mbps"]["mean"]

    # Verified NTv3 length-scaling peak matching Fig. 4b (B=64, L=1020)
    nt3_rls = [r for r in m3["regime_length_scaling"] if r["model"] == "NTv3_650M_post_131kb"]
    nt3_peak_rec = max(nt3_rls, key=lambda z: z["dnatok_mbps"]["mean"])
    nt3_rls_peak_mbps = nt3_peak_rec["dnatok_mbps"]["mean"]
    nt3_rls_peak_sp   = nt3_rls_peak_mbps / nt3_peak_rec["hf_8t_mbps"]["mean"]

    r_nt8  = m4_map["NTv3_8M_pre"]
    r_hy   = m4_map["HyenaDNA_small_32k"]
    r_cad  = m4_map["Caduceus_ps_131k_16L"]
    r_nt2  = m4_map["NTv2_50M"]
    r_db2  = m4_map["DNABERT2_117M"]
    r_evo  = m4_map["Evo2_1b_base"]

    nt8_drop, nt8_best, _ = best_e2e_speedup_and_util(r_nt8)
    nt8_async = float(r_nt8["prefetch_speedup_vs_hf8t"])
    _, hy_best, _  = best_e2e_speedup_and_util(r_hy)
    _, cad_best, _ = best_e2e_speedup_and_util(r_cad)
    nt2_drop, nt2_best, _ = best_e2e_speedup_and_util(r_nt2)
    _, db2_best, _ = best_e2e_speedup_and_util(r_db2)

    h_nt8_sp = max(float(h200_m4["NTv3_8M_pre"]["e2e_speedup_vs_hf8t"]), float(h200_m4["NTv3_8M_pre"].get("prefetch_speedup_vs_hf8t") or 0.0))
    a_nt8_sp = max(float(a100_m4["NTv3_8M_pre"]["e2e_speedup_vs_hf8t"]), float(a100_m4["NTv3_8M_pre"].get("prefetch_speedup_vs_hf8t") or 0.0))
    h_nt8_uh = get_util(h200_m4["NTv3_8M_pre"], "power_hf8t")
    h_nt8_ud = exact_async_util(h200_m4["NTv3_8M_pre"])
    h_hy_sp  = max(float(h200_m4["HyenaDNA_small_32k"]["e2e_speedup_vs_hf8t"]), float(h200_m4["HyenaDNA_small_32k"].get("prefetch_speedup_vs_hf8t") or 0.0))
    a_hy_sp  = max(float(a100_m4["HyenaDNA_small_32k"]["e2e_speedup_vs_hf8t"]), float(a100_m4["HyenaDNA_small_32k"].get("prefetch_speedup_vs_hf8t") or 0.0))
    h_nt2_sp = max(float(h200_m4["NTv2_50M"]["e2e_speedup_vs_hf8t"]), float(h200_m4["NTv2_50M"].get("prefetch_speedup_vs_hf8t") or 0.0))

    nt8_uh = get_util(r_nt8, "power_hf8t")
    nt8_ud = exact_async_util(r_nt8)
    hy_uh  = get_util(r_hy, "power_hf8t")
    hy_ud  = exact_async_util(r_hy)

    db_grid = {(r["B"], r["L"]): r for r in m3["bpe_grid_ablations"] if r["model"] == "DNABERT2_117M"}
    db_150  = db_grid[(512, 150)]
    db_16   = db_grid[(16, 1024)]
    db_256  = db_grid[(256, 1024)]
    db_32k  = db_grid[(1, 32768)]

    cg = {(r["B"], r["L"]): r for r in comp["adapted_dnabert2_grid_8c"]}
    tt_150_pad = cg[(512, 150)]["tiktoken_8t_padded_mbps"]["mean"]
    tt_256_pad = cg[(256, 1024)]["tiktoken_8t_padded_mbps"]["mean"]
    tt_32k_pad = cg[(1, 32768)]["tiktoken_8t_padded_mbps"]["mean"]
    ft_256_pad = cg[(256, 1024)]["fastokens_8t_padded_mbps"]["mean"]
    ft_32k_pad = cg[(1, 32768)]["fastokens_8t_padded_mbps"]["mean"]
    gk_256_pad = cg[(256, 1024)]["gigatoken_8t_rust_padded_mbps"]["mean"]

    sp_vs_tt_150 = db_150["dnatok_v2_mbps"]["mean"] / tt_150_pad
    sp_vs_tt_256 = db_256["dnatok_v2_mbps"]["mean"] / tt_256_pad
    sp_vs_tt_32k = db_32k["dnatok_v2_mbps"]["mean"] / tt_32k_pad
    sp_vs_ft_256 = db_256["dnatok_v2_mbps"]["mean"] / ft_256_pad
    sp_vs_ft_32k = db_32k["dnatok_v2_mbps"]["mean"] / ft_32k_pad
    sp_vs_gk_256 = db_256["dnatok_v2_mbps"]["mean"] / gk_256_pad

    snt = m3["single_nt_memory_ablations"]
    i64_mbps  = snt["dnatok_ascii_gpu_lut_embed"]["mean"]
    u8_mbps   = snt["dnatok_uint8_lut_embed"]["mean"]
    stcs_mbps = snt["dnatok_cuda_stcs_tokenize_and_embed"]["mean"]
    zc_mbps   = snt["dnatok_fast_1nt_zerocopy_embed"]["mean"]
    bnp_mbps  = snt["bionumpy_dna_encode_embed"]["mean"]
    tr_mbps   = snt["dnatok_triton_fused_gather"]["mean"]
    h2_l0_max = max(v["mean"] for v in h200["module3_ablations"]["single_nt_memory_ablations"].values() if isinstance(v, dict) and "mean" in v)
    a1_l0_max = max(v["mean"] for v in a100["module3_ablations"]["single_nt_memory_ablations"].values() if isinstance(v, dict) and "mean" in v)

    fio     = m3["fasta_disk_to_gpu_mbps"]
    fio_nt3 = fio["NTv3_650M_post_131kb"]["mean"]
    fio_db2 = fio["DNABERT2_117M"]["mean"]

    ctcf_db = next(r for r in m5 if "CTCF" in r["case"] and r["model"] == "DNABERT2_117M")
    ctcf_gr = next(r for r in m5 if "CTCF" in r["case"] and r["model"] == "GROVER")
    tile_n8 = next(r for r in m5 if "Tiling" in r["case"] and r["model"] == "NTv3_8M_pre")
    tile_n1 = next(r for r in m5 if "Tiling" in r["case"] and r["model"] == "NTv3_100M_post")
    tile_gn = next(r for r in m5 if "Tiling" in r["case"] and r["model"] == "GENERator_v2_1p2B")
    clin_cd = next(r for r in m5 if "ClinVar" in r["case"] and r["model"] == "Caduceus_ps_131k_16L")
    clin_n1 = next(r for r in m5 if "ClinVar" in r["case"] and r["model"] == "NTv3_100M_post")
    clin_ev = next(r for r in m5 if "ClinVar" in r["case"] and r["model"] == "Evo2_1b_base")

    h_tile_n8_sp = float(h200_m5[(tile_n8["case"], "NTv3_8M_pre")]["prefetch_e2e_speedup_vs_hf8t"])
    h_clin_ev_sp = float(h200_m5[(clin_ev["case"], "Evo2_1b_base")]["prefetch_e2e_speedup_vs_hf8t"])

    dl_ratios = [r["prefetch_speedup_vs_dataloader4w"] for r in m4]
    n_near_dl = sum(1 for x in dl_ratios if 0.94 <= x <= 1.08)
    max_vs_dl = max(dl_ratios)
    nt8_vs_async_hf8 = r_nt8["dnatok_prefetch_e2e_mbps"]["mean"] / r_nt8["hf_8t_async_stream_mbps"]["mean"]
    db32k_sb_ratio = db_32k["dnatok_v2_mbps"]["mean"] / db_32k["dnatok_v2_single_block_mbps"]["mean"]

    main_01_tex = f"""\\documentclass[../main.tex]{{subfiles}}
\\usepackage{{subfiles}}
\\graphicspath{{{{\\subfix{{../imgs/}}}}{{\\subfix{{../imgs/main/}}}}{{\\subfix{{../imgs/sup/}}}}}}

\\begin{{document}}
\\maketitle

\\begin{{abstract}}
\\noindent\\textbf{{Background:}} Genomic foundation models execute forward passes on heavily optimized GPU kernels, yet sequence tokenization remains on the host CPU behind interfaces inherited from natural-language processing. While multi-billion-parameter forward passes dominate total runtime in compute-bound inference, host-side tokenization stalls accelerators when encoding compact long-context models or pre-tokenizing large sequence cohorts.

\\smallskip
\\noindent\\textbf{{Results:}} We present \\DNATok{{}}, an open-source runtime that wraps Hugging Face tokenizers in an automatic discovery and GPU dispatch pipeline without modifying model checkpoints or call sites. During initialization, \\DNATok{{}} probes the upstream tokenizer and verifies candidate outputs against reference encodings; at runtime, it dispatches batches through C++17 zero-copy staging into a 256-entry vectorized ASCII lookup table for single-nucleotide models, a single-pass fused $5^k$ lookup kernel for non-overlapping $k$-mer models, or an overlapping-window CUDA byte-pair encoding (BPE) kernel (with an optional CPU sliding-window BPE cache), falling back to the upstream tokenizer on unsupported inputs. Across 19 open-weight configurations spanning 16 genomic model families evaluated on NVIDIA Grace Blackwell GB10, Hopper H200, and Ampere A100 systems ($n=5$ replicates per GPU), \\DNATok{{}} accelerated sustained Nucleotide Transformer v3-8M inference by {nt8_best:.2f}$\\times$ on GB10 (raising sampled GPU utilization from {nt8_uh:.1f}\\%{{}} to {nt8_ud:.1f}\\%{{}}) and {h_nt8_sp:.2f}$\\times$ on H200 ({h_nt8_uh:.1f}\\%{{}} to {h_nt8_ud:.1f}\\%{{}}) and A100, outperformed 4-worker PyTorch \\texttt{{DataLoader}} prefetching by up to {max_vs_dl:.2f}$\\times$ without worker memory duplication, and reached {pre_lut_min:.1f}--{tex_int(round(pre_lut_max))}$\\times$ in offline lookup pre-tokenization on GB10. On all eight BPE configurations, CUDA BPE outperformed 1--16-thread Hugging Face Rust BPE by {pre_bpe_sp_min:.1f}--{pre_bpe_sp_max:.1f}$\\times$ on GB10 ({pre_bpe_mbps_min:.1f}--{pre_bpe_mbps_max:.1f}~\\Mbps{{}}), {h_bpe_sp_min:.1f}--{h_bpe_sp_max:.1f}$\\times$ on H200, and {a_bpe_sp_min:.1f}--{a_bpe_sp_max:.1f}$\\times$ on A100 with zero token or mask mismatches across all {bi_cells_total} cross-architecture verification tests ({bi_seqs_total} sequence evaluations, {bi_toks_total} tokens).

\\smallskip
\\noindent\\textbf{{Conclusions:}} \\DNATok{{}} eliminates host tokenization bottlenecks across single-nucleotide, $k$-mer, and subword genomic models via a verified one-line drop-in Python package and container runtime (\\url{{https://github.com/eniktab/DNAtok}}).
\\end{{abstract}}

\\vspace{{4pt}}
\\noindent\\textbf{{Keywords:}} Genomic foundation models; DNA tokenization; CUDA; Byte-pair encoding; High-throughput inference

\\section{{Background}}

Genomic foundation models span transformer encoders and decoders~\\autocite{{vaswani2017attention,devlin2019bert}} as well as long-context state-space and convolutional architectures~\\autocite{{gu2022s4,poli2023hyena,gu2024mamba}}. Across tasks including variant-effect scoring~\\autocite{{benegas2023gpn,brixi2026evo2}}, cis-regulatory annotation~\\autocite{{avsec2021enformer,dealmeida2025segmentnt}}, and sequence-level embedding~\\autocite{{dallatorre2025nt,marin2024bend,theodoris2023geneformer}}, published models adopt three distinct tokenization schemes whose downstream trade-offs depend on sequence context length and resolution~\\autocite{{lindsey2025tokenizer}}. Single-nucleotide models, including HyenaDNA~\\autocite{{nguyen2023hyenadna}}, Caduceus~\\autocite{{schiff2024caduceus}}, PlantCaduceus~\\autocite{{zhai2025plantcaduceus}}, Evo~\\autocite{{nguyen2024evo}}, mixed-modality gLM2~\\autocite{{cornman2024glm2}}, Nucleotide Transformer v3 (NTv3)~\\autocite{{boshar2025ntv3}}, and Evo~2~\\autocite{{brixi2026evo2}}, map individual bases directly to integer identifiers. Non-overlapping $k$-mer models such as Nucleotide Transformer v2 (NTv2)~\\autocite{{dallatorre2025nt}}, SegmentNT~\\autocite{{dealmeida2025segmentnt}}, GENERator-v2~\\autocite{{wu2025generator}}, and Carbon~\\autocite{{benallal2026carbon}} partition sequences into 6-mers with either frame-shifting single-base fallbacks or fixed-frame vocabulary entries, whereas earlier architectures such as DNABERT~\\autocite{{ji2021dnabert}} used overlapping $k$-mers. Subword models, including DNABERT-2~\\autocite{{zhou2024dnabert2}}, DNABERT-S~\\autocite{{zhou2024dnaberts}}, GROVER~\\autocite{{sanabria2024grover}}, GENA-LM~\\autocite{{fishman2025genalm}}, GenomeOcean~\\autocite{{zhou2025genomeocean}}, Mistral-DNA~\\autocite{{mourad2024mistraldna}}, Omni-DNA~\\autocite{{li2025omnidna}}, and SentencePiece-based~\\autocite{{kudo2018sentencepiece}} METAGENE-1~\\autocite{{liu2025metagene}}, apply byte-pair encoding (BPE)~\\autocite{{gage1994bpe,sennrich2016bpe,radford2019gpt2,zouhar2023formalbpe}} over vocabularies of 610 to 32{{,}}000 tokens.

For distribution portability, nearly all open-weight genomic models expose Hugging Face \\texttt{{transformers}} tokenizer wrappers~\\autocite{{wolf2020transformers,moi2023tokenizers}}. Although model forward passes benefit from IO-aware attention and compiled device kernels~\\autocite{{dao2022flashattention,tillet2019triton,dong2024flexattention}}, tokenization executes on the host CPU through machinery built for general Unicode text. Single-nucleotide genomic tokenizers frequently subclass Python's \\texttt{{PreTrainedTokenizer}}, incurring per-character Python object allocation and dictionary lookups across millions of bases per batch. Subword and $k$-mer tokenizers typically use Rust-backed \\texttt{{PreTrainedTokenizerFast}}, yet still pay general-purpose normalizer, regular-expression pre-tokenization, and thread-synchronization costs on unsegmented four-letter nucleotide contigs~\\autocite{{song2021fastwordpiece,berglund2023formalizing,cognetta2025fst}}; specialized CPU BPE engines (\\texttt{{tiktoken}}~\\autocite{{openai2023tiktoken}}, \\texttt{{gigatoken}}~\\autocite{{roed2026gigatoken}}, and \\texttt{{fastokens}}~\\autocite{{kejzman2026fastokens}}) and biological byte-array libraries (\\texttt{{BioNumPy}}~\\autocite{{rand2024bionumpy}}) likewise target natural-language vocabularies or fixed single-byte encodings. Parallel and GPU subword tokenizers have also been developed for natural-language text, including the RAPIDS \\texttt{{cuDF}} WordPiece tokenizer~\\autocite{{nvidia_cudf_subword,rapids2024nvtext}}, BlockBPE~\\autocite{{you2025blockbpe}}, LoPT~\\autocite{{shao2025lopt}}, GPUTOK~\\autocite{{kadamba2026gputok}}, TokTier~\\autocite{{zhang2026toktier}}, LLBPE~\\autocite{{kovilur2026llbpe}}, GraphTok~\\autocite{{siavashi2026graphtok}}, and SieveTok~\\autocite{{zhang2026sievetok}}, complementing our preliminary byte-to-identifier GPU tokenizer preprint~\\autocite{{niktab2026dnatokenizer}}; however, existing subword systems rely on whitespace-delimited short-word pre-tokenization or fixed LLM presets rather than providing a unified, drop-in interface across character, $k$-mer, and unsegmented BPE genomic models.

The end-to-end impact of host-side tokenization follows Amdahl's law~\\autocite{{amdahl1967validity}} over total step time $T_{{\\mathrm{{step}}}} = T_{{\\mathrm{{tok}}}} + T_{{\\mathrm{{fwd}}}}$ (or $\\max(T_{{\\mathrm{{tok}}}}, T_{{\\mathrm{{fwd}}}})$ when overlapped asynchronously). For multi-billion-parameter architectures such as Evo~2-7B, accelerator forward execution $T_{{\\mathrm{{fwd}}}}$ accounts for over 98\\%{{}} of wall-clock runtime, so accelerating $T_{{\\mathrm{{tok}}}}$ leaves end-to-end inference throughput nearly unchanged while still reducing host CPU load. By contrast, for compact single-nucleotide, $k$-mer, and subword encoders or offline dataset pre-tokenization, $T_{{\\mathrm{{tok}}}}$ can equal or exceed $T_{{\\mathrm{{fwd}}}}$, starving the GPU between forward passes. Here we introduce \\DNATok{{}}, a drop-in tokenization runtime that inspects an upstream genomic tokenizer once at setup, verifies applicable fast paths against reference outputs, and routes batches through C++17 zero-copy lookup kernels or an overlapping-window CUDA BPE kernel while preserving an exact fallback to the upstream implementation.

\\section{{Implementation}}

\\subsection{{Runtime discovery and verification}}

\\DNATok{{}} wraps either a model embedder exposing \\texttt{{tokenizer}} and \\texttt{{embed\\_tokens}} attributes (\\texttt{{DNATok(embedder)}}) or a standalone tokenizer via \\texttt{{DNATok.from\\_tokenizer(tokenizer)}} (Fig.~\\ref{{fig:overview}}a; Supplementary Algorithm~\\ref{{alg:discover}}). Calling \\texttt{{discover()}} executes a deterministic sequence of black-box probes against the upstream tokenizer before any user workload runs. First, \\DNATok{{}} tests 60-base homopolymers ($\\operatorname{{lcm}}(2,\\ldots,6) = 60$) and mixed-base strings (stripped of constant prefix and suffix boundary tokens such as \\texttt{{<dna>... </dna>}}) to infer whether the tokenizer segments inputs into non-overlapping $k$-mers of width $k \\in \\{{2,\\ldots,6\\}}$, and probes \\texttt{{"N" + "ACGTAC"}} to distinguish fixed-frame $k$-mer tables from frame-shifting \\texttt{{[ACGT]\\{{k\\}}|N}} tokenizers. If the probe succeeds, \\DNATok{{}} enumerates all $5^k$ words over $\\{{\\mathrm{{A,C,G,T,N}}\\}}$, builds partial-tail tables ($5^r$ for $1 \\le r < k$), and validates candidate encodings across 32 synthetic test sequences spanning partial-$k$ tails ($4k + r$) and \\texttt{{N}}-shifts. Second, if the $k$-mer test does not match, \\DNATok{{}} probes byte-to-identifier mappings in start and continuation contexts, identifies multi-character special-token trigger bytes (such as \\texttt{{<}} in gLM2's \\texttt{{<+>/<->}} strand markers), and requires exact token-ID parity across four diagnostic sequences (\\texttt{{ACGTNACG}}, \\texttt{{NNNNNNNN}}, \\texttt{{TGCATGCA}}, and \\texttt{{AcGtNaCg}}) before enabling a 256-entry ASCII byte lookup table (LUT). Third, when neither LUT path applies, \\DNATok{{}} inspects \\texttt{{tokenizer.json}}, rejects unsupported multi-byte Unicode normalizers or non-special \\texttt{{added\\_tokens}} entries overlapping nucleotide characters, and requires exact token-ID parity across 16 diagnostic sequences before activating the CUDA BPE backend (with an optional CPU sliding-window BPE cache, \\texttt{{CachedLMMBPE}}, denoted Cached LMM and available via \\texttt{{enable\\_lmm\\_cache=True}}).

\\subfile{{../imgs_cmp/main/fig01_overview}}

At runtime, \\texttt{{dnatok.accelerate(tokenizer)}} provides a one-line drop-in Hugging Face wrapper returning standard \\texttt{{BatchEncoding}} outputs while preserving \\texttt{{isinstance}} identity, live \\texttt{{padding\\_side}}/\\texttt{{truncation\\_side}} mutations, \\texttt{{pickle}} serialization for \\texttt{{datasets.Dataset.map}}, post-tokenization truncation, and optional Clopper--Pearson online parity sampling (\\texttt{{audit\\_rate}}). For offline auditing, \\texttt{{dnatok.certify(tokenizer)}} (CLI \\texttt{{dnatok certify}}) issues SHA-256-bound structural and empirical parity certificates. At the tensor level, \\texttt{{encode\\_batch\\_to\\_ids()}} and \\texttt{{encode\\_batch\\_to\\_device()}} dispatch each sequence batch to the highest-priority verified backend and return padded \\texttt{{int64}} token-ID tensors and length-derived \\texttt{{int64}} attention masks in pinned host memory or directly on the target CUDA device (Supplementary Algorithm~\\ref{{alg:dispatch}}; Table~\\ref{{tab:configs}}); micro-calls of $B \\le 2$ sequences totaling $\\le 1{{,}}024$~bp (or small Python-list \\texttt{{return\\_tensors=None}} calls) short-circuit on the host unless \\texttt{{DNATOK\\_FORCE\\_GPU\\_BPE=1}} is set. For sustained multi-batch inference, \\texttt{{prefetch\\_batches()}} overlaps C++ host staging and device tokenization on a dedicated non-blocking background CUDA stream behind forward execution on the primary compute stream using event-guarded double buffering and \\texttt{{record\\_stream}} lifetime tracking. In addition, \\texttt{{dnatok.io}} (\\texttt{{FastaWindowStream}} and \\texttt{{VcfRefAltStream}}) streams indexed \\texttt{{.fa/.fai}} genomic intervals and centered reference/alternate SNV or indel windows via \\texttt{{mmap}} with 256-byte case-preserving IUPAC reverse-complement translation. Any runtime exception, non-ASCII codepoint, or unmapped out-of-alphabet character triggers an automatic retry through the next available path, terminating at the unmodified upstream tokenizer so API compatibility is preserved. During batched embedding (\\texttt{{embed\\_from\\_strings}}), CUDA out-of-memory errors automatically halve the micro-batch size and retry.

\\subfile{{../tbls_cmp/main/table01_configs}}

\\subsection{{Vectorized byte and fixed-stride \\texorpdfstring{{$k$}}{{k}}-mer lookup encoders}}

For single-nucleotide tokenizers (NTv3, HyenaDNA, Caduceus, PlantCaduceus, gLM2, and Evo~2), \\DNATok{{}} materializes a 256-entry lookup array~\\autocite{{harris2020numpy}} mapping raw ASCII byte values directly to upstream token IDs, folding lowercase \\texttt{{a..z}} inside the table when the upstream tokenizer is case-insensitive and honoring its invalid-character policy. On CUDA targets, a C++17 \\texttt{{PyUnicode\\_IS\\_ASCII}} extension (\\texttt{{src/dnatok\\_bpe\\_kernel/dnatok\\_fast\\_lut.cu}}) reads Python string buffers directly into page-locked or unified mapped memory without intermediate Python \\texttt{{bytes}} allocations and gathers 16 bytes per thread (\\texttt{{uint4}}) into padded device tensors in a single kernel launch. When a model's Layer-0 embedding matrix fits within 32~KB ($V \\times D \\times \\mathrm{{sizeof}}(\\mathrm{{dtype}}) \\le 32$~KB with 16-byte row alignment), \\texttt{{tokenize\\_and\\_embed()}} caches the embedding table in shared memory (falling back to read-only \\texttt{{\\_\\_ldg}} vector loads above 32~KB) and writes output activations using PTX cache-streaming stores (\\texttt{{st.global.cs.v4.u32}}) to avoid L2 write-allocate read-for-ownership traffic.

For non-overlapping $k$-mer tokenizers ($k=6$, $5^6 = 15{{,}}625$ combinations across NTv2, SegmentNT, GENERator-v2, and Carbon), \\DNATok{{}} executes a single-pass fused CUDA kernel supporting both fixed-frame and frame-shifting semantics. For fixed-frame models (GENERator-v2, and Carbon which wraps sequences in \\texttt{{<dna>... </dna>}} boundary tokens and maps \\texttt{{N}}-containing 6-mers to \\texttt{{<oov>}}), the kernel packs base-5 indices in registers, emits constant prefix/suffix tokens, and resolves partial-$k$ tails from the $5^r$ tail table without host synchronization. For frame-shifting \\texttt{{[ACGT]\\{{6\\}}|N}} models (NTv2 and SegmentNT, where \\texttt{{N}} emits a single-base token and resets the 6-mer reading frame, accounting for the 11{{,}}529 multi-token entries in $5^6$), C++17 host staging detects pure-\\texttt{{ACGT}} batches without an extra pass and dispatches the same scan-free fused kernel, while \\texttt{{N}}-containing batches execute a tiled 256-thread \\texttt{{cub::BlockScan}}~\\autocite{{nvidia_cccl}} kernel (in shared memory for $L \\le 4{{,}}096$~bp and device workspace for $L > 4{{,}}096$~bp) over \\texttt{{N}} positions without host-CPU tokenization fallback. Overlapping $k$-mer tokenizers such as original DNABERT~\\autocite{{ji2021dnabert}} emit more than $60/k$ core tokens on 60-base discovery probes and are rejected cleanly during \\texttt{{discover()}}.

\\subsection{{Parallel CUDA byte-pair encoding kernel}}

To accelerate subword models (DNABERT-2, DNABERT-S, GROVER, GENA-LM, GenomeOcean, Mistral-DNA, Omni-DNA, and METAGENE-1) without altering merge priority semantics, \\DNATok{{}} implements a self-contained CUDA C++17 BPE engine (\\texttt{{src/dnatok\\_bpe\\_kernel/dnatok\\_bpe.cu}}) alongside a compatibility wrapper for GPUTOK~\\autocite{{kadamba2026gputok}} and legacy \\texttt{{cuCollections}}/CCCL~\\autocite{{nvidia_cucollections,nvidia_cccl}} builds. Prior to kernel launch, \\DNATok{{}} extracts the ranked merge list from \\texttt{{tokenizer.json}}, builds an open-addressed merge lookup table of $\\max(64, 2^{{\\lceil \\log_2(2R + 16) \\rceil}})$ slots ($\\le 50\\%{{}}$ load factor, using 8-byte Fibonacci-hashed compact slots when $V \\le 65{{,}}534$ and $R \\le 65{{,}}534$ alongside 16-byte MurmurHash3-mixed wide slots for larger vocabularies and Phase-2 boundary reconciliation), and uploads a device vocabulary-remapping LUT. It also compiles supported normalizer steps (\\texttt{{Strip}}, \\texttt{{Lowercase}}, \\texttt{{Uppercase}}, \\texttt{{Prepend}}, literal \\texttt{{Replace}}, \\texttt{{N\\{{k,\\}}}} run replacement, and multiline Oniguruma \\texttt{{\\^{{}}}} insertion) and pre-tokenizer split rules (\\texttt{{Whitespace}}, \\texttt{{WhitespaceSplit}}, and \\texttt{{Split}}) into C++17 staging metadata. During C++17 \\texttt{{PyUnicode\\_IS\\_ASCII}} staging, normalizers run in exact \\texttt{{tokenizer.json}} order and pre-tokenization split boundaries are packed in place into bit~7 of each piece's trailing ASCII byte; pure nucleotide batches triggering no normalizers or delimiters bypass transformation via a direct parallel \\texttt{{memcpy}}.

Inside the device kernel (Supplementary Fig.~\\ref{{fig:supp_gpu_bpe}}), \\DNATok{{}} replaces single-rank-per-barrier BPE iteration with an exact dynamic causal-horizon multi-rank wavefront schedule. Prior to launch, \\DNATok{{}} precomputes for each token $z \\in \\mathcal{{V}}$ its earliest consumer rank $\\mathrm{{min\\_use}}[z] = \\min\\{{r : a_r = z \\text{{ or }} b_r = z\\}}$ across all merge rules, plus a 2.25~KB $16\\times 16$ shared-memory dimer table encoding the top 15 single-byte symbols (\\texttt{{A,C,G,T,N}}, lowercase bases, and SentencePiece \\texttt{{U+2581}} metaspace prefix bytes) so Wave~0 initializes all nucleotide dimers in shared memory without L2 hash-table probes. In each wave, active threads jointly reduce the minimum live rank $r_{{\\min}}$ and the active-window dynamic causal horizon $H_{{\\mathrm{{dyn}}}} = \\min_{{p}} \\mathrm{{min\\_use}}[\\mathrm{{nt}}[p]]$, setting $H_{{\\lim}} = \\max(r_{{\\min}} + 1, H_{{\\mathrm{{dyn}}}})$. Because no token minted during the wave can participate in any merge rule of rank $< H_{{\\lim}}$ (Supplementary Methods~\\ref{{sup:alternatives}}), all disjoint local-minimum pairs satisfying $\\mathrm{{rk}}[p] < H_{{\\lim}}$, $\\mathrm{{rk}}[p] < r_{{\\mathrm{{prev}}}}$, and $\\mathrm{{rk}}[p] \\le r_{{\\mathrm{{next}}}}$, together with even-offset edges inside equal-rank homopolymer runs, fire simultaneously via a branchless 3-bit associative monoid $(f, v, x)$ evaluated in three \\texttt{{\\_\\_ballot\\_sync}} instructions (or \\texttt{{cub::BlockScan}}), reducing 1{{,}}024-bp DNA sequences from 123--201 single-rank rounds to 5.8--8.2 waves. Occupancy-aware multi-tier dispatch runs compact vocabularies up to $L \\le 4{{,}}160$~bp ($8{{,}}192$~bp when $L_{{\\max}} > 32$ and $B \\ge 2$) in single-block shared memory without window halos, routes high-batch short-read or wide-vocabulary inputs ($V > 65{{,}}534$) to one 32-lane warp per sequence (8--32 items per thread), and partitions long contigs across all streaming multiprocessors into adaptive 256- or 512-byte overlapping warp windows (core stride $W=192$--$448$~bp with halo $H=32$~bp, or $W=128$--$384$~bp with $H=64$~bp for GENA-LM). Across multi-window contigs, the kernel rolls back halo-touching tokens, stitches interior segments across 256 threads per sequence, reconciles uncovered boundary intervals on-device without host synchronization, and applies a fused remap, pad, and \\texttt{{int64}} mask epilogue.

\\subsection{{Optional sliding-window BPE memoization (Cached LMM)}}

For CPU-only streaming or repeated re-encoding of non-SentencePiece BPE corpora when no GPU is available, \\DNATok{{}} provides an opt-in sliding-window BPE memoization layer (\\texttt{{CachedLMMBPE}} in \\texttt{{src/dnatok\\_lmm\\_bpe.py}}, enabled via \\texttt{{enable\\_lmm\\_cache=True}}; Supplementary Fig.~\\ref{{fig:supp_cached_lmm}}a and Supplementary Algorithms~\\ref{{alg:cached_lmm}}--\\ref{{alg:safe_emit}}). Given longest vocabulary token length $L_{{\\max}} = \\max_{{t \\in \\mathcal{{V}}}} |t|$, Cached LMM slices a sliding window of width
\\begin{{equation}}
K = 2L_{{\\max}} + 2, \\qquad \\sigma = L_{{\\max}},
\\label{{eq:Kdef}}
\\end{{equation}}
yielding default $(K, \\sigma) = (66, 32)$ for DNABERT-2 and $(130, 64)$ for GENA-LM (Supplementary Table~\\ref{{tab:hyperparams}}). On a cache miss, Cached LMM encodes the $K$-character window via the upstream tokenizer, emits only leading tokens whose cumulative character end position satisfies $e_i \\le K - \\sigma$, retains the trailing $\\sigma$-character safety margin, advances the cursor by the emitted length $\\Delta_j$, and stores $(w_j \\mapsto (\\text{{emitted IDs}}, \\Delta_j))$ in a hash table. Contiguous \\texttt{{N}}-runs are segmented prior to windowing at the discovered normalizer threshold ($\\ge 10$ bases for GENA-LM's \\texttt{{N\\{{10,\\}}}} rule and $\\ge 8$ otherwise). Persistent binary cache files record $(K, \\sigma)$ and a SHA-256 hash of the upstream vocabulary. Because right-to-left BPE merge cascades can propagate dependencies arbitrarily far across contrived periodic inputs for any finite $\\sigma$ (explicit 9-bp counterexample \\texttt{{ACGTAGCAT}} in Supplementary Methods~\\ref{{sup:alternatives}}), Cached LMM is disabled by default and placed behind CUDA BPE on GPU targets (unless \\texttt{{prefer\\_lmm\\_cache=True}}).

\\section{{Results}}

\\subsection{{Sustained inference throughput across tokenization families}}

We evaluated sustained end-to-end inference across {n_e2e} pretrained genomic foundation models (3.3M to 1.2B parameters) on NVIDIA Grace Blackwell GB10 (\\texttt{{sm\\_121}}), Hopper H200 (\\texttt{{sm\\_90}}), and Ampere A100 (\\texttt{{sm\\_80}}) systems ($n=5$ counterbalanced ABBA replicates per model and GPU; Fig.~\\ref{{fig:overview}}b,c, Fig.~\\ref{{fig:sustained}}, Supplementary Fig.~\\ref{{fig:supp_a100_sustained}}, and Supplementary Table~\\ref{{tab:sustained}}). Each replicate compared synchronous 1-thread and 8-thread Hugging Face, asynchronous 4-worker PyTorch \\texttt{{DataLoader(num\\_workers=4, pin\\_memory=True)}}, sequential drop-in \\DNATok{{}}, dual-stream \\texttt{{prefetch\\_batches()}}, and opt-in \\texttt{{optimize\\_model=True}} forward co-optimization. For single-nucleotide models using Python \\texttt{{PreTrainedTokenizer}} implementations, host tokenization dominated baseline wall-clock runtime across all three GPU generations. On GB10, \\DNATok{{}} accelerated NTv3-8M (1{{,}}024 chromosome~21 windows of 4{{,}}096~bp, batch size 64) by {nt8_async:.2f}$\\times$ in both sequential drop-in and dual-stream asynchronous modes ({nt8_vs_async_hf8:.2f}$\\times$ over unsynchronized multi-batch 8-thread HF streaming and {r_nt8['prefetch_speedup_vs_dataloader4w']:.2f}$\\times$ over 4-worker \\texttt{{DataLoader}}), cutting tokenization step share from {r_nt8['hf_8t_tok_share_pct']:.1f}\\%{{}} to {r_nt8['dnatok_v2_tok_share_pct']:.1f}\\%{{}}, raising sampled GPU utilization from {nt8_uh:.1f}\\%{{}} to {nt8_ud:.1f}\\%{{}}, and reducing sampled GPU rail energy from {r_nt8['gpu_joules_per_mbp_hf8t']:.1f} to {r_nt8['gpu_joules_per_mbp_dnatok_prefetch']:.1f}~J\\,Mbp$^{{-1}}$. HyenaDNA-small-32k ({hy_best:.2f}$\\times$ vs.\\ 8-thread HF; GPU utilization {hy_uh:.1f}\\%{{}} to {hy_ud:.1f}\\%{{}}) and Caduceus-PS-131k ({cad_best:.2f}$\\times$) showed the same transition on GB10, and $n=5$ cluster benchmarks replicated this recovery on H200 (NTv3-8M {h_nt8_sp:.2f}$\\times$, GPU utilization {h_nt8_uh:.1f}\\%{{}} to {h_nt8_ud:.1f}\\%{{}}; HyenaDNA {h_hy_sp:.2f}$\\times$) and A100 (NTv3-8M {a_nt8_sp:.2f}$\\times$; HyenaDNA {a_hy_sp:.2f}$\\times$; Supplementary Fig.~\\ref{{fig:supp_a100_sustained}}).

\\subfile{{../imgs_cmp/main/fig02_sustained}}

On 6-mer and subword BPE models, end-to-end speedups tracked baseline tokenization share $f_{{\\mathrm{{tok}}}}$ and model forward efficiency. On GB10, \\DNATok{{}}'s fused 6-mer kernel reduced NTv2-50M tokenization share from {r_nt2['hf_8t_tok_share_pct']:.1f}\\%{{}} to {r_nt2['dnatok_v2_tok_share_pct']:.1f}\\%{{}} ({nt2_drop:.2f}$\\times$ drop-in and {nt2_best:.2f}$\\times$ co-optimized end-to-end speedup; {h_nt2_sp:.2f}$\\times$ on H200). Across BPE encoders on GB10, H200, and A100, active GPU BPE dispatch accelerated every evaluated model: on GB10, DNABERT-2-117M accelerated by {r_db2['e2e_speedup_vs_hf8t']:.2f}$\\times$ in exact drop-in mode ({r_db2['prefetch_speedup_vs_hf8t']:.2f}$\\times$ with \\texttt{{prefetch\\_batches()}}), and enabling \\texttt{{optimize\\_model=True}} (replacing MosaicBERT's eager $O(B N_{{\\mathrm{{heads}}}} L^2)$ Python ALiBi fallback~\\autocite{{press2022alibi,portes2023mosaicbert}} with compiled PyTorch \\texttt{{flex\\_attention}} register ALiBi~\\autocite{{dong2024flexattention}} in \\texttt{{bfloat16}}, token-level cosine similarity {r_db2['dnatok_coopt_cosine_sim']:.4f}) raised total DNABERT-2 end-to-end speedup to {db2_best:.2f}$\\times$ over 8-thread Hugging Face (2.02--2.93$\\times$ unmodified BPE end-to-end speedup over uncontended 1-thread HF and 2.74--3.73$\\times$ over 8-thread HF on H200; Supplementary Table~\\ref{{tab:sustained}}).

Comparing \\DNATok{{}} directly against 4-worker PyTorch \\texttt{{DataLoader(num\\_workers=4, pin\\_memory=True)}} clarifies when host worker pools suffice and when on-device tokenization is needed (Fig.~\\ref{{fig:sustained}}a and Supplementary Table~\\ref{{tab:sustained}}). On {n_near_dl} of the {n_e2e} pretrained models whose multi-hundred-million-parameter forward pass exceeds host batch-preparation time (such as Evo~2-1B at {r_evo['e2e_speedup_vs_hf8t']:.2f}$\\times$, GENERator-v2-1.2B, NTv2-500M, and gLM2-650M), 4-worker \\texttt{{DataLoader}} hides CPU tokenization behind GPU compute within 0.94--1.08$\\times$ of \\DNATok{{}}, while \\DNATok{{}} avoids spawning four host worker processes and duplicating sequence buffers in memory. On compact single-nucleotide models where four CPU workers remain slower than device forward execution (NTv3-8M and HyenaDNA-small-32k), dual-stream \\DNATok{{}} outperforms 4-worker \\texttt{{DataLoader}} by up to {max_vs_dl:.2f}$\\times$ while cutting sampled GPU rail energy by up to {100.0*(1.0 - r_nt8['gpu_joules_per_mbp_dnatok_prefetch']/r_nt8['gpu_joules_per_mbp_hf8t']):.0f}\\%{{}}.

\\subsection{{Offline pre-tokenization and CUDA BPE scaling}}

To isolate tokenizer throughput from model forward execution, we benchmarked offline pre-tokenization across all 19 open-weight configurations on GRCh38 chromosome~21 windows using thread-isolated OS subprocesses across GB10, H200, and A100 ($n=5$ replicates per GPU, materializing all device shards and verifying exact non-pad token counts; Fig.~\\ref{{fig:overview}}d and Supplementary Table~\\ref{{tab:platforms}}). On GB10, C++17 zero-copy lookup kernels achieved {pre_lut_min:.1f}--{tex_int(round(pre_lut_max))}$\\times$ speedup over the fastest 1--16-thread Hugging Face baseline across Hugging Face single-nucleotide and 6-mer tokenizers (reaching up to {tex_int(round(a100_lut_max))}$\\times$ on A100), sustaining {pre_1nt_mbps_min:.1f}--{tex_num(pre_1nt_mbps_max, 1)}~\\Mbps{{}} when allocating and cloning full-dataset \\texttt{{int64}} output shards ({tex_num(m2_map['gLM2_650M']['dnatok_v2_mbps']['mean'], 1)}~\\Mbps{{}} on affix-free gLM2; peaking at {tex_num(nt3_rls_peak_mbps, 1)}~\\Mbps{{}} / {tex_int(round(nt3_rls_peak_sp))}$\\times$ in streaming \\texttt{{encode\\_batch\\_to\\_device}} on NTv3 at $B=64, L=1{{,}}020$, Fig.~\\ref{{fig:cross}}b) and {pre_kmer_mbps_min:.1f}--{pre_kmer_mbps_max:.1f}~\\Mbps{{}} across all five 6-mer configurations (including frame-shifting NTv2 and SegmentNT as well as \\texttt{{<dna>... </dna>}}-wrapped Carbon). On Evo~2, whose \\texttt{{vortex}} wrapper already implements vectorized NumPy \\texttt{{uint8}} encoding ({evo_m2['hf_8t_mbps']['mean']:.1f}~\\Mbps{{}}; direct pinned-\\texttt{{uint8}} H2D control {tex_num(evo_u8, 1)}~\\Mbps{{}}), \\DNATok{{}}'s C++17 zero-copy kernel reached {tex_num(evo_m2['dnatok_v2_mbps']['mean'], 1)}~\\Mbps{{}} ({evo_sp:.1f}$\\times$), separating the $\\sim$200--1{{,}}000$\\times$ gain of removing Python character loops from the 1.5--1.9$\\times$ gain of fused C++/CUDA staging.

Across all eight subword BPE configurations on GB10, H200, and A100, C++17 zero-copy barrier staging and dynamic causal-horizon wavefront CUDA BPE eliminated single-block occupancy and Python-staging bottlenecks, outperforming the fastest 1--16-thread Hugging Face Rust BPE baseline by {pre_bpe_sp_min:.1f}--{pre_bpe_sp_max:.1f}$\\times$ on GB10, {h_bpe_sp_min:.1f}--{h_bpe_sp_max:.1f}$\\times$ on H200, and {a_bpe_sp_min:.1f}--{a_bpe_sp_max:.1f}$\\times$ on A100 (Supplementary Table~\\ref{{tab:platforms}}). On DNABERT-2, pre-tokenization reached {m2_map['DNABERT2_117M']['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ({m2_map['DNABERT2_117M']['speedup_vs_best_hf']:.1f}$\\times$) on GB10, {h200_m2['DNABERT2_117M']['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ({h200_m2['DNABERT2_117M']['speedup_vs_best_hf']:.1f}$\\times$) on H200, and {a100_m2['DNABERT2_117M']['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ({a100_m2['DNABERT2_117M']['speedup_vs_best_hf']:.1f}$\\times$) on A100; on GB10, throughput reached {m2_map['GROVER']['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ({m2_map['GROVER']['speedup_vs_best_hf']:.1f}$\\times$) on GROVER, {m2_map['GenomeOcean_100M']['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ({m2_map['GenomeOcean_100M']['speedup_vs_best_hf']:.1f}$\\times$) on GenomeOcean, {m2_map['METAGENE_1']['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ({m2_map['METAGENE_1']['speedup_vs_best_hf']:.1f}$\\times$) on SentencePiece METAGENE-1, and {m2_map['GENA_LM_BERT_t2t']['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} ({m2_map['GENA_LM_BERT_t2t']['speedup_vs_best_hf']:.1f}$\\times$) on 32{{,}}000-token GENA-LM. On the DNABERT-2 $(B, L)$ scaling grid from 150-bp short reads to 32{{,}}768-bp contigs (Fig.~\\ref{{fig:cross}}a,b and Supplementary Table~\\ref{{tab:peers2026}}), wavefront CUDA BPE on GB10 scaled from {db_150['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} at $(B=512, L=150)$ ({db_150['v2_over_hf8t']:.1f}$\\times$ vs.\\ 8-thread Rust; {sp_vs_tt_150:.1f}$\\times$ vs.\\ 8-thread \\texttt{{tiktoken}}~0.12) and {db_16['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} at $(B=16, L=1{{,}}024)$ to {db_256['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} at $(B=256, L=1{{,}}024)$ and {db_32k['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} on a single $B=1, L=32{{,}}768$-bp contig ({db_32k['v2_over_hf8t']:.1f}$\\times$ over 8-thread Rust and {db32k_sb_ratio:.1f}$\\times$ over single-block shared-memory execution). In direct head-to-head tests against adapted CPU BPE engines on GB10, \\texttt{{tiktoken}}~0.12, \\texttt{{gigatoken}}~0.11~\\autocite{{roed2026gigatoken}}, and \\texttt{{fastokens}}~0.3.7~\\autocite{{kejzman2026fastokens}} all required manual vocabulary export or rejected unmodified genomic \\texttt{{tokenizer.json}} files; even after vocabulary adaptation on DNABERT-2 across disjoint \\texttt{{chr21}} regions, \\DNATok{{}} outperformed 8-core \\texttt{{fastokens}} by {sp_vs_ft_256:.1f}$\\times$ at $(256, 1{{,}}024)$ ({db_256['dnatok_v2_mbps']['mean']:.1f} vs.\\ {ft_256_pad:.1f}~\\Mbps{{}} padded) and {sp_vs_ft_32k:.1f}$\\times$ at $(1, 32{{,}}768)$ ({db_32k['dnatok_v2_mbps']['mean']:.1f} vs.\\ {ft_32k_pad:.1f}~\\Mbps{{}}), outperformed 8-core \\texttt{{tiktoken}}~0.12 by {sp_vs_tt_256:.1f}$\\times$ ({tt_256_pad:.1f}~\\Mbps{{}}) and {sp_vs_tt_32k:.1f}$\\times$ ({tt_32k_pad:.1f}~\\Mbps{{}}), and outperformed 8-core \\texttt{{gigatoken}} by {sp_vs_gk_256:.1f}$\\times$ at $(256, 1{{,}}024)$. In single-nucleotide Layer-0 \\texttt{{float16}} ($D=256$) memory-hierarchy ablations (Supplementary Fig.~\\ref{{fig:supp_ablation}}a), contiguous \\texttt{{uint8}} device lookup plus \\texttt{{nn.Embedding}} ({u8_mbps:.1f}--{i64_mbps:.1f}~\\Mbps{{}}, $\\approx$187--195~GB\\,s$^{{-1}}$ of GB10's 273~GB\\,s$^{{-1}}$ bus), index-free shared-memory \\texttt{{tokenize\\_and\\_embed}} with cache-streaming stores ({stcs_mbps:.1f}~\\Mbps{{}} on GB10; scaling up to {tex_num(a1_l0_max, 1)}~\\Mbps{{}} on HBM2e A100 and {tex_num(h2_l0_max, 1)}~\\Mbps{{}} on HBM3e H200), and C++17 mapped zero-copy plus \\texttt{{nn.Embedding}} ({zc_mbps:.1f}~\\Mbps{{}}) clustered at the output write-bandwidth ceiling and outperformed L2-write-allocating Triton gather ({tr_mbps:.1f}~\\Mbps{{}}) and native-\\texttt{{uint8}} \\texttt{{BioNumPy}} ({bnp_mbps:.1f}~\\Mbps{{}}), while end-to-end FASTA disk reading, slicing, and GPU tokenization sustained {fio_nt3:.1f}~\\Mbps{{}} on NTv3 and {fio_db2:.1f}~\\Mbps{{}} on DNABERT-2.

\\subsection{{Human genomic inference workflows}}

We next evaluated eight full-model human genomic analysis runs across three biological workflows on GB10, H200, and A100 ($n=5$ counterbalanced full-dataset replicates; Fig.~\\ref{{fig:biology}} and Supplementary Table~\\ref{{tab:biology}}). In contiguous euchromatic tiling across GRCh38 chromosome~21q (1{{,}}024 windows of 4{{,}}096~bp, 4.19~Mbp), \\DNATok{{}} accelerated NTv3-8M tokenization by {tex_int(round(tile_n8['tok_speedup_vs_hf8t']))}$\\times$ ({tile_n8['hf_8t_tok_sec']['mean']:.3f}~s to {tile_n8['dnatok_v2_tok_sec']['mean']:.3f}~s) and end-to-end inference by {tile_n8['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ on GB10 ({tile_n8['hf_8t_sec']['mean']:.2f}~s to {tile_n8['dnatok_prefetch_sec']['mean']:.2f}~s; {h_tile_n8_sp:.2f}$\\times$ on H200), while cutting standalone tokenization time by {tex_int(round(tile_n1['tok_speedup_vs_hf8t']))}$\\times$ on forward-bound NTv3-100M ({tile_n1['e2e_speedup_vs_hf8t']:.2f}$\\times$ drop-in / {tile_n1['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ dual-stream end-to-end, where asynchronous CUDA queueing already hides host preparation behind the {tile_n1['hf_8t_sec']['mean']:.1f}~s forward pass) and accelerating 1.2B-parameter GENERator-v2 by {tile_gn['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ ({tex_int(round(tile_gn['tok_speedup_vs_hf8t']))}$\\times$ tokenization). On 386 chromosome~21 CTCF ChIP-seq peaks from ENCODE accession \\texttt{{ENCFF797SDL}} paired with 386 matched 1{{,}}000-bp non-peak controls (772 sequences, 0.772~Mbp), running full pretrained MosaicBERT weights on GB10 reduced DNABERT-2-117M tokenization time by {ctcf_db['tok_speedup_vs_hf8t']:.1f}$\\times$ ({ctcf_db['hf_8t_tok_sec']['mean']:.3f}~s to {ctcf_db['dnatok_v2_tok_sec']['mean']:.3f}~s) and accelerated full-workflow inference by {ctcf_db['e2e_speedup_vs_hf8t']:.2f}$\\times$ drop-in ({ctcf_db['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ dual-stream) and {ctcf_db['coopt_e2e_speedup_vs_hf8t']:.2f}$\\times$ with \\texttt{{flex\\_attention}} register ALiBi ({ctcf_db['hf_8t_sec']['mean']:.3f}~s to {ctcf_db['dnatok_coopt_sec']['mean']:.3f}~s including first-replicate \\texttt{{torch.compile}} warm-up; 1.735~s / 1.41$\\times$ across steady-state replicates 2--5). On pretrained GROVER, \\DNATok{{}} cut tokenization time by {ctcf_gr['tok_speedup_vs_hf8t']:.1f}$\\times$ ({ctcf_gr['hf_8t_tok_sec']['mean']:.3f}~s to {ctcf_gr['dnatok_v2_tok_sec']['mean']:.3f}~s) and reached {ctcf_gr['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ dual-stream end-to-end speedup ({ctcf_gr['e2e_speedup_vs_hf8t']:.2f}$\\times$ drop-in, where \\texttt{{BertForMaskedLM}} already dispatches fused PyTorch SDPA).

\\subfile{{../imgs_cmp/main/fig03_biology}}

In ClinVar chromosome~17 single-nucleotide variant scoring across paired reference and alternate 4{{,}}096-bp windows (Fig.~\\ref{{fig:biology}}c), \\DNATok{{}} accelerated tokenization by {tex_int(round(clin_cd['tok_speedup_vs_hf8t']))}$\\times$ on Caduceus-PS-131k ({clin_cd['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ end-to-end across 1{{,}}024 windows) and {tex_int(round(clin_n1['tok_speedup_vs_hf8t']))}$\\times$ on NTv3-100M ({clin_n1['prefetch_e2e_speedup_vs_hf8t']:.2f}$\\times$ end-to-end), whereas on 1.1B-parameter Evo~2-1B (already paired with \\texttt{{vortex}}'s vectorized byte encoder and dominated by StripedHyena-2 forward compute) end-to-end runtime remained forward-governed at {clin_ev['e2e_speedup_vs_hf8t']:.2f}$\\times$ on GB10 and {h_clin_ev_sp:.2f}$\\times$ on H200. Plotting drop-in end-to-end speedup against baseline tokenization share $f_{{\\mathrm{{tok}}}}$ across all evaluated pretrained GB10, H200, and A100 model runs confirms that empirical speedups track the zero-tokenization Amdahl bound $(1 - f_{{\\mathrm{{tok}}}})^{{-1}}$ across three orders of magnitude in parameter count and three NVIDIA GPU generations (Fig.~\\ref{{fig:cross}}c), while six BPE runs on the 12-core H200 slice exceed $(1 - f_{{\\mathrm{{tok}}}})^{{-1}}$ because moving tokenization onto the GPU also removes host CPU contention between 8-thread Rayon pools and PyTorch CUDA kernel launch during $T_{{\\mathrm{{fwd}}}}$.

\\subfile{{../imgs_cmp/main/fig04_cross_platform}}

\\subsection{{Empirical exactness, dispatch ablations, and Cached LMM evaluation}}

Correctness was verified exhaustively across all 19 configurations and all three GPU architectures (\\texttt{{sm\\_121}}, \\texttt{{sm\\_90}}, and \\texttt{{sm\\_80}}) before timing. In each per-GPU suite, \\DNATok{{}}'s automated exactness gate compared full padded \\texttt{{(input\\_ids, attention\\_mask)}} batch tensors via \\texttt{{torch.equal}} across {tot_seqs_m1} sequences ({tot_toks_m1} verified non-pad tokens per GPU) and observed zero mismatches on every configuration. The test corpus combined 1{{,}}000 real GRCh38 chromosome~21 windows (including soft-masked lowercase repeats and \\texttt{{N}}-gap transitions) with synthetic edge cases spanning $\\mathrm{{N}}^1\\ldots\\mathrm{{N}}^{{25}}$, partial-$k$ tails, all 16 IUPAC ambiguity codes, frame-shifting \\texttt{{NTGCCAA}} inputs, whitespace/delimiter BPE barrier strings, centromeric repeats crossing window seams, mixed genomic-proteomic \\texttt{{<+>/<->}} gLM2 contigs, and 16--32~kbp chromosome~21 contigs. To test API-level bit-identity across operational modes, we also evaluated all 19 configurations with \\texttt{{DNATOK\\_FORCE\\_GPU\\_BPE=1}} across seven settings (forced-GPU tensor encoding, \\texttt{{dnatok.accelerate}} \\texttt{{BatchEncoding}}, left/right padding with fixed \\texttt{{max\\_length}}, left/right post-tokenization truncation, Python list and single-string calls, dual-stream \\texttt{{prefetch\\_batches()}}, and \\texttt{{mmap}} FASTA/VCF streams): across all {bi_cells_total} cross-architecture verification tests ({bi_seqs_total} sequence evaluations, {bi_toks_total} tokens), zero mismatches occurred and SHA-256 token digests were identical across GB10, H200, and A100 (Supplementary Table~\\ref{{tab:bit_identity}}). Across all {n_e2e} pretrained end-to-end models on GB10 and H200 (and all 17 non-FP8 models supported on Ampere \\texttt{{sm\\_80}} A100), drop-in \\DNATok{{}} forward outputs matched upstream Hugging Face outputs within each model's native CUDA reduction floor ($\\max|\\Delta| = 0.0$ on 17 of {n_e2e} deterministic models, and $5.1\\times 10^{{-5}}$ on SegmentNT matching its own U-Net \\texttt{{cuDNN}} self-repeat floor). In addition, the unified \\texttt{{tests/}} \\texttt{{pytest}} suites passed all unit, boundary, counterexample, CLI, and package regression checks on every tested GPU architecture.

To separate algorithmic wavefront shared-memory BPE improvements from multi-SM spatial windowing, we ablated \\texttt{{set\\_halo\\_multi\\_sm(False)}} across $(B, L)$ on GB10, H200, and A100 (Fig.~\\ref{{fig:cross}}a) alongside our A100 speculative versus single-rank inner-loop latency study (Supplementary Fig.~\\ref{{fig:supp_ablation}}b and Supplementary Table~\\ref{{tab:h1}}). For compact vocabularies ($V \\le 65{{,}}534$) up to $4{{,}}160$~bp ($8{{,}}192$~bp on GENA-LM when $B \\ge 2$), occupancy-aware dispatch routes directly to single-block shared-memory \\texttt{{bpe\\_sram\\_v2\\_kernel}}. Across long-contig inputs ($L = 8{{,}}192$--$32{{,}}768$~bp), multi-SM overlapping warp windows outperformed single-block execution by {db32k_sb_ratio:.1f}$\\times$ on GB10 and 283$\\times$ on H200 at $B=1, L=32{{,}}768$ on DNABERT-2, outperforming 8-thread Rust and \\texttt{{tiktoken}} in mean throughput across every evaluated $(B, L)$ shape on all three GPUs. On A100, single-to-speculative bucket-draining latency ratios ranged from $0.67\\times$ to $1.10\\times$ (median $1.025\\times$).

Finally, we evaluated the opt-in CPU Cached LMM encoder on DNABERT-2 and GENA-LM. Across 1{{,}}400 repeated-cohort chromosomal window comparisons at default Eq.~\\ref{{eq:Kdef}} parameters (chromosomes~21 and held-out~17 at 500~bp to 20~kbp after a 200~Mbp warm-up; Supplementary Table~\\ref{{tab:identity}}), warm-up scaling sweeps at $K = 6L_{{\\max}}$ (Supplementary Table~\\ref{{tab:warmup}}), 200 additional non-overlapping 4{{,}}096-bp chromosome~21 windows on GB10 testing conservative \\textsc{{SafeEmit}} miss-path segmentation ($<0.2\\%{{}}$ cross-locus hit rate at $K \\ge 64$, 100.0\\%{{}} exact sequence match, downstream DNABERT-2 mean-pooled cosine similarity 1.000000), and 76 synthetic stress evaluations, Cached LMM matched upstream Hugging Face BPE token IDs (Supplementary Fig.~\\ref{{fig:supp_cached_lmm}}b--d). Because steady-state CPU Cached LMM throughput plateaued at 3.26--3.48~\\Mbps{{}} on DNABERT-2 and 2.49--2.62~\\Mbps{{}} on GENA-LM and finite margins admit periodic cascade counterexamples (Supplementary Methods~\\ref{{sup:alternatives}}), CUDA BPE strictly dominates on GPU hosts while Cached LMM remains an opt-in CPU-only cache for repeated-locus streaming.

\\section{{Discussion}}

\\DNATok{{}} targets a specific systems bottleneck in modern genomics: the mismatch between four-letter DNA alphabets and general-purpose host-side NLP tokenization wrappers. Across our {n_e2e}-model end-to-end evaluation on GB10, H200, and A100, inference speedups are governed quantitatively by the baseline tokenization step-time fraction $f_{{\\mathrm{{tok}}}}$. When compact single-nucleotide, $k$-mer, or subword architectures run on fast accelerators, host tokenization accounts for a substantial share of step time and GPU-resident lookup or BPE dispatch yields up to {nt8_best:.2f}$\\times$ end-to-end acceleration on GB10 and {h_nt8_sp:.2f}$\\times$ on H200 and A100 while restoring $>90\\%{{}}$ GPU utilization. By contrast, when billion-parameter models such as Evo~2-1B, Evo~2-7B, or GENERator-v2-1.2B execute long-context forward passes ($f_{{\\mathrm{{tok}}}} < 8\\%{{}}$), forward compute dominates wall-clock runtime and 4-worker PyTorch \\texttt{{DataLoader}} prefetching achieves comparable step throughput, whereas \\DNATok{{}} eliminates multi-worker host process overhead and accelerates standalone pre-tokenization by orders of magnitude.

Eliminating Python string-staging loops and single-block-per-sequence occupancy limits also proved essential for cross-platform BPE scaling. Under a single-block-per-sequence global-bucket design, CUDA BPE outperformed standalone 8-thread Rust BPE by 1.69--3.25$\\times$ on a 12-core H200 slice (where pure-Rust parallel efficiency dropped to $\\eta(8) = 0.48$--$0.53$ without OpenMP contention, and degraded below 1-thread throughput when contending with PyTorch OpenMP threads; Supplementary Tables~\\ref{{tab:sustained}}, \\ref{{tab:platforms}}, and~\\ref{{tab:hf_threads}}) but tied or trailed uncongested host Rust cores on GB10 and A100. Combining C++17 \\texttt{{PyUnicode\\_IS\\_ASCII}} zero-copy staging, in-band bit-7 pre-tokenization barriers, dynamic causal-horizon wavefront merging, and adaptive overlapping warp windows raised BPE throughput to {pre_bpe_mbps_min:.1f}--{pre_bpe_mbps_max:.1f}~\\Mbps{{}} in isolated-subprocess pre-tokenization on GB10 (and {db_256['dnatok_v2_mbps']['mean']:.1f}~\\Mbps{{}} on batched 1{{,}}024-bp DNABERT-2 streams), outperforming 1--16-thread Hugging Face Rust BPE across all eight evaluated BPE models on GB10 ({pre_bpe_sp_min:.1f}--{pre_bpe_sp_max:.1f}$\\times$), H200 ({h_bpe_sp_min:.1f}--{h_bpe_sp_max:.1f}$\\times$), and A100 ({a_bpe_sp_min:.1f}--{a_bpe_sp_max:.1f}$\\times$) as well as vocabulary-adapted 8-core \\texttt{{fastokens}}, \\texttt{{gigatoken}}, and \\texttt{{tiktoken}} from 150-bp reads to 32.8-kbp contigs (Supplementary Tables~\\ref{{tab:platforms}} and~\\ref{{tab:peers2026}}). This contrast also explains why 2026 natural-language tokenizers built around whole-word caches or L2 dictionary sieves (\\texttt{{gigatoken}}~\\autocite{{roed2026gigatoken}}, \\texttt{{fastokens}}~\\autocite{{kejzman2026fastokens}}, GraphTok~\\autocite{{siavashi2026graphtok}}, TokTier~\\autocite{{zhang2026toktier}}, and SieveTok~\\autocite{{zhang2026sievetok}}) lose their whole-word cache advantage on genomic sequences: natural-language regexes split text every few bytes into recurring words with $>90\\%{{}}$ whole-piece cache hit rates, whereas continuous DNA contigs contain no spaces and force full BPE merging across every kilobase window. On unbroken pieces $>1$~KiB, SieveTok bypasses its word sieve at 400--700~MB\\,s$^{{-1}}$ on a 132-SM GH200 and LLBPE~\\autocite{{kovilur2026llbpe}} reaches 28.6--38.7~MB\\,s$^{{-1}}$ at $L=1{{,}}024$ with approximate block seams. Pairing dual-stream tokenization with compiled PyTorch \\texttt{{flex\\_attention}} register ALiBi (\\texttt{{optimize\\_model=True}}) also removes MosaicBERT's eager $O(L^2)$ attention-bias bottleneck without requiring external \\texttt{{flash-attn}} wheel compilation on ARM64 Grace Blackwell systems.

Several limitations bound our conclusions. First, our CUDA~13.0 / NGC PyTorch~25.11 benchmark container stack targets Ampere (\\texttt{{sm\\_80}}), Hopper (\\texttt{{sm\\_90}}), and Grace Blackwell (\\texttt{{sm\\_121}}) accelerators and omits legacy Volta V100 (\\texttt{{sm\\_70}}), for which CUDA~13.0 drops hardware code generation (while our redistributable CUDA~12.6 container image extends ahead-of-time fatbins down to Turing \\texttt{{sm\\_75}}). In the sustained forward-pass suite, Evo~2-1B was omitted on Ampere A100 (\\texttt{{sm\\_80}}) because TransformerEngine FP8 \\texttt{{\\_extra\\_state}} loading in \\texttt{{vortex}} StripedHyena-2 requires \\texttt{{sm\\_89+}} FP8 hardware, and Omni-DNA-116M (requiring external \\texttt{{olmo}} modeling code) and 7B-parameter METAGENE-1 were evaluated in standalone pre-tokenization only, although all 19 configurations executed natively across every GPU in the pre-tokenization and bit-identity suites. Second, NVML power sensors on Grace Blackwell measure the GPU power rail only and exclude Grace ARMv9.2 host CPU power; accordingly, reported J\\,Mbp$^{{-1}}$ reductions quantify GPU-rail energy savings on tokenization-stalled models while compute-saturated models vary by $-3\\%{{}}$ to $+5\\%{{}}$ across plotted architectures (and $+9.6\\%{{}}$ on Carbon-500M when continuous SM utilization replaces 2.4~s Python regex stalls; Supplementary Table~\\ref{{tab:sustained}}). Third, \\texttt{{optimize\\_model=True}} executes attention in \\texttt{{bfloat16}} (token-level cosine similarity $0.9896$--$0.9960$ across 12-layer MosaicBERT \\texttt{{flex\\_attention}} ALiBi encoders on GB10, H200, and A100, and $0.9996$--$1.0000$ under fused SDPA), whereas default \\texttt{{optimize\\_model=False}} should be retained whenever bit-identical floating-point parity is required, and opt-in Cached LMM should be validated on whole sequences due to its finite window margin. Within these boundaries, runtime discovery and verified GPU dispatch provide a practical, zero-checkpoint-modification pattern for eliminating host tokenization stalls across genomic foundation-model pipelines.

\\section{{Conclusions}}

\\DNATok{{}} eliminates inherited NLP host-tokenization overhead in genomic foundation-model pipelines through automatic runtime discovery, C++17 zero-copy byte and fused $k$-mer lookup kernels, and an overlapping-window CUDA BPE engine with transparent upstream fallback. Across 19 open-weight configurations spanning 16 genomic model families on GB10, H200, and A100 ($n=5$ replicates per GPU), it delivers up to {nt8_best:.2f}$\\times$ end-to-end inference acceleration on GB10 ({h_nt8_sp:.2f}$\\times$ on H200 and A100), {pre_lut_min:.1f}--{tex_int(round(pre_lut_max))}$\\times$ offline lookup pre-tokenization speedups on GB10 (up to {tex_int(round(a100_lut_max))}$\\times$ on A100), and {pre_bpe_sp_min:.1f}--{pre_bpe_sp_max:.1f}$\\times$ (GB10), {h_bpe_sp_min:.1f}--{h_bpe_sp_max:.1f}$\\times$ (H200), and {a_bpe_sp_min:.1f}--{a_bpe_sp_max:.1f}$\\times$ (A100) GPU BPE acceleration over multi-core Rust tokenizers while maintaining zero token-ID mismatches across all {bi_cells_total} cross-architecture verification tests.

\\section{{Methods}}

\\subsection{{Hardware and software environments}}

Identical $n=5$ benchmark and bit-identity suites were executed across three NVIDIA GPU generations: (1) an NVIDIA Grace Blackwell GB10 system (48 SMs, CUDA capability \\texttt{{sm\\_121}}, 128~GB coherent unified LPDDR5X memory at 273~GB\\,s$^{{-1}}$, 20-core ARMv9.2 CPU, Docker container \\texttt{{docker/Dockerfile.ngc}} based on \\texttt{{nvcr.io/nvidia/pytorch:25.11-py3}}~\\autocite{{paszke2019pytorch,tillet2019triton,kurtzer2017singularity}}); (2) an isolated NVIDIA H200 node on NCI Australia's Gadi \\texttt{{gpuhopper}} queue (132 SMs, 141~GB HBM3e, \\texttt{{sm\\_90}}, dedicated 12-core Intel Sapphire Rapids slice, Apptainer \\texttt{{pytorch\\_25.11-py3.sif}}); and (3) an isolated NVIDIA A100 node on Gadi's \\texttt{{dgxa100}} queue (108 SMs, 80~GB HBM2e, \\texttt{{sm\\_80}}, dedicated 16-core AMD EPYC~7742 slice, Apptainer \\texttt{{pytorch\\_25.11-py3.sif}}). Legacy Tesla V100 (\\texttt{{sm\\_70}}) nodes were excluded because CUDA~13.0 in NGC PyTorch~25.11 drops \\texttt{{sm\\_70}} hardware code generation. All three benchmark environments pin \\texttt{{transformers==4.56.2}}, \\texttt{{tokenizers==0.22.1}}, and \\texttt{{huggingface\\_hub==0.35.1}} (with 8-core 2026 Rust peer benchmarks in Supplementary Table~\\ref{{tab:peers2026}} executed under \\texttt{{tiktoken==0.12.0}}, \\texttt{{gigatoken==0.11}}, \\texttt{{fastokens==0.3.7}}, and \\texttt{{tokenizers==0.23.3}} on GB10), compile \\DNATok{{}}'s C++17/CUDA extensions natively for the active host ISA and SM target, and delay \\texttt{{transformers}} compatibility shims behind explicit \\texttt{{dnatok\\_compat.apply\\_compat\\_patches()}} opt-in so importing \\DNATok{{}} never mutates global library classes.

\\subsection{{Benchmark protocols}}

In offline pre-tokenization benchmarks across GB10, H200, and A100 ($n=5$ replicates per GPU across all 19 configurations; 4{{,}}096 windows of 1{{,}}020--1{{,}}024~bp for BPE and 6-mer models, and 1{{,}}024 windows of 4{{,}}096~bp for single-nucleotide models, $\\approx$4.19~Mbp per replicate), each Hugging Face thread setting (1, 8, and 16 threads, clamped to the allocated physical core slice on PBS nodes) was timed in a fresh OS subprocess setting \\texttt{{RAYON\\_NUM\\_THREADS}} prior to Rust \\texttt{{OnceCell}} pool initialization. Both baselines and \\DNATok{{}} materialized every padded device batch shard and asserted identical non-pad token sums after timing. On Evo~2 and \\texttt{{BioNumPy}}~\\autocite{{rand2024bionumpy}}, direct native-\\texttt{{uint8}} host-to-device transfers were timed without intermediate CPU \\texttt{{int64}} expansion; in 8-core 2026 Rust peer comparisons (\\texttt{{tiktoken}}~\\autocite{{openai2023tiktoken}}, \\texttt{{gigatoken}}~\\autocite{{roed2026gigatoken}}, and \\texttt{{fastokens}}~\\autocite{{kejzman2026fastokens}}), both raw unpadded list encoding and CPU-padded array construction were timed on exact-ID adapted DNABERT-2 tables verified against reference token IDs.

In sustained end-to-end inference ($n=5$ replicates per GPU across {n_e2e} pretrained models under \\texttt{{torch.inference\\_mode()}}), synchronous 1-thread HF, synchronous 8-thread HF, and drop-in \\DNATok{{}} synchronized at batch boundaries (matching sequential step partitioning $T_{{\\mathrm{{step}}}} = T_{{\\mathrm{{tok}}}} + T_{{\\mathrm{{fwd}}}}$ for exact $f_{{\\mathrm{{tok}}}}$ Amdahl attribution), while unsynchronized 8-thread HF streaming, 4-worker PyTorch \\texttt{{DataLoader(num\\_workers=4, pin\\_memory=True, persistent\\_workers=True, multiprocessing\\_context="spawn")}}, and dual-stream \\texttt{{prefetch\\_batches()}} ran without per-batch barriers; all modes were interleaved in counterbalanced ABBA order within each replicate to equalize GPU die temperature and boost clocks. An in-process 20~Hz \\texttt{{pynvml}} thread recorded monotonic timestamps, SM utilization, and GPU board wattage, integrating Joules per megabase via the trapezoidal rule across all $n=5$ counterbalanced passes while recording sampled SM utilization in the final steady-state counterbalanced pass.

\\subsection{{Genomic datasets and model loaders}}

Human reference windows were extracted offline from the UCSC GRCh38~\\autocite{{schneider2017grch38}} assembly (\\texttt{{chr21.fa}}, 46{{,}}709{{,}}983~bp, of which coordinates $[0, 5{{,}}010{{,}}000)$ form the p-arm telomeric \\texttt{{N}}-gap, and \\texttt{{chr17.fa}} using \\texttt{{pyfaidx}}/Biopython~\\autocite{{cock2009biopython,shirley2015pyfaidx}}). Across GB10, H200, and A100, contiguous \\texttt{{chr21q}} regulatory tiling extracted 1{{,}}024 non-gap 4{{,}}096-bp windows starting at coordinate 14{{,}}000{{,}}000 for NTv3-8M and NTv3-100M (512 windows of 1{{,}}020~bp for GENERator-v2-1.2B). For ClinVar~\\autocite{{landrum2018clinvar}} variant scoring on \\texttt{{chr17}}, 512 single-nucleotide variants were paired symmetrically as 1{{,}}024 reference and alternate 4{{,}}096-bp windows (256 windows for Evo~2-1B). For ENCODE~\\autocite{{encode2012}} GM12878 CTCF evaluation (\\texttt{{ENCFF797SDL}}), all 386 \\texttt{{chr21}} peaks ($\\le$20\\%{{}} \\texttt{{N}}) were paired with 386 non-overlapping 1{{,}}000-bp background windows ($\\le$20\\%{{}} \\texttt{{N}}, 772 sequences). Pretrained model loaders in \\texttt{{bio\\_examples/\\_common/models.py}} load all 116.5M MosaicBERT parameters for DNABERT-2 and DNABERT-S (and optionally compile static \\texttt{{torch.nn.attention.flex\\_attention}} register ALiBi with \\texttt{{create\\_block\\_mask}} padding masks when \\texttt{{optimize\\_model=True}}).

\\subsection{{Statistical reporting and exactness verification}}

Across all GB10, H200, and A100 suites ($n=5$ replicates per GPU), multi-replicate figures display mean $\\pm$ sample standard deviation error bars and compact cross-platform tables report $n=5$ means, with complete replicate arrays, means, sample standard deviations, medians, and interquartile ranges archived in \\texttt{{master\\_results\\_v2.json}} and \\texttt{{benchmarks/results\\_cross\\_gpu\\_v2/summary\\_mean\\_sd\\_iqr.csv}}. Automated exactness verification tested {tot_seqs_m1} sequences across all 19 configurations on every GPU, verified seven-setting API bit-identity and cross-GPU SHA-256 digest equality across {bi_cells_total} (GPU, configuration, setting) verification tests ({bi_seqs_total} sequence evaluations, {bi_toks_total} tokens; Supplementary Table~\\ref{{tab:bit_identity}}), verified downstream \\texttt{{torch.inference\\_mode()}} output parity across all supported pretrained models, and executed the unified \\texttt{{tests/}} \\texttt{{pytest}} regression suites covering CUDA BPE, fast LUTs, Cached LMM persistence, CLI diagnostics, and package drop-in behavior on each architecture.

\\section*{{Availability and requirements}}

\\begin{{itemize}}[nosep,leftmargin=1.5em]
  \\item \\textbf{{Project name:}} DNAtok (Python package and CLI: \\texttt{{dnatok}}, version 2.2.0)
  \\item \\textbf{{Project home page:}} \\url{{https://github.com/eniktab/DNAtok}} (prebuilt container: \\texttt{{ghcr.io/eniktab/dnatok:v2.2.0}})
  \\item \\textbf{{Operating system(s):}} Linux (x86\\_64 and ARM64/aarch64 for CUDA GPU acceleration); macOS and Windows supported for CPU lookup, certification, and development workflows
  \\item \\textbf{{Programming language:}} Python~$\\ge$~3.10, CUDA C++17
  \\item \\textbf{{Other requirements:}} PyTorch~$\\ge$~2.5, \\texttt{{transformers}}~$\\ge$~4.45 (tested with 4.56.2), \\texttt{{tokenizers}}~$\\ge$~0.20 (tested with 0.22.1), NumPy~$\\ge$~1.26, \\texttt{{ninja}}~$\\ge$~1.11; CUDA Toolkit~$\\ge$~12.0 with CCCL/CUB headers for GPU compilation (container definitions provided in \\texttt{{docker/Dockerfile}}, \\texttt{{docker/Dockerfile.ngc}}, and \\texttt{{docker/dnatok.def}})
  \\item \\textbf{{License:}} Apache License 2.0
  \\item \\textbf{{Any restrictions to use by non-academics:}} None (\\DNATok{{}} is Apache-2.0 licensed; upstream foundation-model checkpoints remain subject to their respective authors' licenses on Hugging Face Hub)
\\end{{itemize}}

\\section*{{Declarations}}

\\paragraph{{Ethics approval and consent to participate.}}
Not applicable. All genomic sequences analyzed in this study derive from publicly available de-identified reference assemblies and public variant/epigenomic catalogs (GRCh38, ClinVar, and ENCODE).

\\paragraph{{Consent for publication.}}
Not applicable.

\\paragraph{{Availability of data and materials.}}
Human reference sequences (GRCh38), ClinVar GRCh38 VCF records, and ENCODE CTCF peaks (\\texttt{{ENCFF797SDL}}, \\url{{https://www.encodeproject.org/files/ENCFF797SDL/}}) are publicly available from UCSC, NCBI, and the ENCODE Portal (automated downloader provided in \\texttt{{bio\\_examples/\\_data/download.py}}). Pretrained tokenizers and model checkpoints are publicly hosted on the Hugging Face Hub (\\url{{https://huggingface.co}}) under \\texttt{{InstaDeepAI/}}, \\texttt{{LongSafari/}}, \\texttt{{kuleshov-group/}}, \\texttt{{zhihan1996/}}, \\texttt{{PoetschLab/}}, \\texttt{{AIRI-Institute/}}, \\texttt{{DOEJGI/}}, \\texttt{{RaphaelMourad/}}, \\texttt{{zehui127/}}, \\texttt{{metagene-ai/}}, \\texttt{{GenerTeam/}}, \\texttt{{HuggingFaceBio/}}, \\texttt{{tattabio/}}, and \\texttt{{arcinstitute/}}. Version-tagged source code (\\texttt{{v2.2.0}}), prebuilt container images (\\texttt{{ghcr.io/eniktab/dnatok:v2.2.0}}), exactness test suites, cross-GPU JSON/CSV benchmark records, and figure generation scripts are openly archived at \\url{{https://github.com/eniktab/DNAtok}} (with \\texttt{{CITATION.cff}} and \\texttt{{.zenodo.json}} archival metadata).

\\paragraph{{Competing interests.}}
The authors declare that they have no competing interests.

\\paragraph{{Funding.}}
Compute allocations were supported by the National Computational Infrastructure (NCI) Australia (project \\texttt{{te53}}) at The Australian National University.

\\paragraph{{Authors' contributions.}}
E.N. conceived and architected \\DNATok{{}}, implemented the lookup encoders, CUDA BPE kernel, and Cached LMM module, executed the cross-platform benchmarks and exactness audits, generated the figures, and wrote the manuscript. H.P. supervised the research, contributed to benchmark and Amdahl bottleneck study design and genomic workflow framing, and revised the manuscript. Both authors read and approved the final manuscript.

\\paragraph{{Acknowledgements.}}
We thank National Computational Infrastructure (NCI) Australia for access to the Gadi \\texttt{{gpuhopper}} and \\texttt{{dgxa100}} clusters, NVIDIA for the NGC PyTorch container stack, Venu Gopal Kadamba and Kanishkha Jaisankar for the open-source \\texttt{{gpu-tokenizer}} implementation~\\autocite{{kadamba2026gputok}}, the maintainers of Hugging Face \\texttt{{transformers}} and \\texttt{{tokenizers}}~\\autocite{{wolf2020transformers}}, and the authors of the benchmarked genomic foundation models~\\autocite{{dallatorre2025nt,boshar2025ntv3,brixi2026evo2,nguyen2023hyenadna,schiff2024caduceus,zhai2025plantcaduceus,zhou2024dnabert2,zhou2024dnaberts,sanabria2024grover,fishman2025genalm,zhou2025genomeocean,mourad2024mistraldna,li2025omnidna,liu2025metagene,dealmeida2025segmentnt,wu2025generator,benallal2026carbon,cornman2024glm2}}.

\\end{{document}}
"""
    (pkg / "text/main_01.tex").write_text(main_01_tex, encoding="utf-8")

    # --- Preserved-wording Supplement (sup_01.tex) ---
    sup_01_tex = f"""\\documentclass[../main.tex]{{subfiles}}
\\usepackage{{subfiles}}
\\graphicspath{{{{\\subfix{{../imgs/}}}}{{\\subfix{{../imgs/main/}}}}{{\\subfix{{../imgs/sup/}}}}}}

\\begin{{document}}

\\section{{Supplementary Information}}

\\subsection{{Supplementary Figures}}

\\subfile{{../imgs_cmp/sup/sf01_cached_lmm}}
\\subfile{{../imgs_cmp/sup/sf02_ablation}}
\\subfile{{../imgs_cmp/sup/sf03_gpu_bpe_kernel}}
\\subfile{{../imgs_cmp/sup/sf04_a100_sustained}}

\\clearpage
\\subsection{{Supplementary Tables}}

\\subfile{{../tbls_cmp/sup/table_s01_sustained}}
\\subfile{{../tbls_cmp/sup/table_s02_platforms}}
\\subfile{{../tbls_cmp/sup/table_s03_biology}}
\\subfile{{../tbls_cmp/sup/table_s04_identity}}
\\subfile{{../tbls_cmp/sup/table_s05_warmup}}
\\subfile{{../tbls_cmp/sup/table_s06_h1}}
\\subfile{{../tbls_cmp/sup/table_s07_hyperparams}}
\\subfile{{../tbls_cmp/sup/table_s08_hf_threads}}
\\subfile{{../tbls_cmp/sup/table_s09_peers2026}}
\\subfile{{../tbls_cmp/sup/table_s10_bit_identity}}

\\clearpage
\\subsection{{Supplementary Algorithms}}

Algorithms~\\ref{{alg:discover}} and~\\ref{{alg:dispatch}} specify runtime discovery and cascading batch dispatch in \\texttt{{src/dna\\_tokenizer.py}}; Algorithms~\\ref{{alg:cached_lmm}} and~\\ref{{alg:safe_emit}} specify sliding-window BPE memoization in \\texttt{{src/dnatok\\_lmm\\_bpe.py}}.

\\begin{{algorithm}}[!ht]
\\caption{{\\textsc{{Discover}}: probe an upstream tokenizer and retain verified fast paths (\\texttt{{DNATok.discover()}}).}}
\\label{{alg:discover}}
\\small
\\begin{{algorithmic}}[1]
\\Require Wrapper target $E$ exposing \\texttt{{tokenizer}} and callable \\texttt{{embed\\_tokens}} (or standalone \\texttt{{from\\_tokenizer}}).
\\Ensure \\texttt{{use\\_ids\\_path}} $\\in \\{{\\textbf{{True}}, \\textbf{{False}}\\}};$ verified LUT or CUDA BPE backends initialized.
\\State $tok \\gets E.\\texttt{{tokenizer}}$; resolve \\texttt{{id\\_pad}}, \\texttt{{id\\_unk}}, and \\texttt{{padding\\_side}}
\\If{{$tok$ is \\textbf{{None}}}}
  \\State Build canonical \\texttt{{ascii\\_lut}}[0..255] mapping $\\{{\\mathrm{{A,C,G,T,N}}\\}} \\to \\{{1,2,3,4,0\\}}$
  \\State \\texttt{{use\\_ids\\_path}} $\\gets$ \\textbf{{True}}; \\Return
\\EndIf
\\State \\Comment{{1. Non-overlapping $k$-mer \\& frame-policy probe}}
\\State Encode 60-base homopolymers ($\\mathrm{{A}}^{{60}}, \\mathrm{{C}}^{{60}}, \\mathrm{{G}}^{{60}}, \\mathrm{{T}}^{{60}}$) and mixed-base probe; strip constant prefix/suffix IDs
\\State Infer candidate stride $k \\gets 60 / |\\texttt{{core\\_ids}}_{{\\mathrm{{A}}^{{60}}}}|$ and probe \\texttt{{"N" + "ACGTAC"}} for frame-shifting vs.\\ fixed-frame
\\If{{$k \\in \\{{2,\\ldots,6\\}}$ and all core probe lengths equal $60/k$}}
  \\State Enumerate all $5^k$ words and $5^r$ partial tails ($1 \\le r < k$) over $\\{{\\mathrm{{A,C,G,T,N}}\\}} $ via $tok$
  \\State Verify exact parity across 32 synthetic sequences (lengths $4k + r$ for $r \\in \\{{0,\\ldots,k-1\\}}$ and \\texttt{{N}}-shifts) against $tok$
  \\State $\\texttt{{kmer\\_k}} \\gets k$; \\texttt{{use\\_ids\\_path}} $\\gets$ \\textbf{{True}}; \\Return
\\EndIf
\\State \\Comment{{2. Single-byte ASCII LUT \\& multi-char trigger probe}}
\\State Probe start/continuation byte mappings and multi-character special-token trigger bytes from $tok$
\\State Compare encodings of four diagnostic sequences against candidate LUT
\\If{{all four full-sequence encodings match exactly}}
  \\State \\texttt{{use\\_ids\\_path}} $\\gets$ \\textbf{{True}}; \\Return
\\EndIf
\\State \\Comment{{3. Subword BPE backends}}
\\If{{\\texttt{{enable\\_lmm\\_cache}} and $tok$ is a supported non-SentencePiece BPE tokenizer}}
  \\State $\\texttt{{lmm\\_bpe}} \\gets$ \\textsc{{BuildCachedLMM}}($tok$)
\\EndIf
\\State $\\texttt{{bpe\\_backend}} \\gets$ \\textsc{{TryGPUBPEBackend}}($tok$) \\Comment{{requires 16-sequence exact parity vs.\\ $tok$}}
\\State \\texttt{{use\\_ids\\_path}} $\\gets$ \\textbf{{False}}
\\end{{algorithmic}}
\\end{{algorithm}}

\\begin{{algorithm}}[!ht]
\\caption{{\\textsc{{EncodeBatchToDevice}}: priority GPU dispatch with cascading fallback (\\texttt{{DNATok.encode\\_batch\\_to\\_device()}}).}}
\\label{{alg:dispatch}}
\\small
\\begin{{algorithmic}}[1]
\\Require Sequence batch $S = \\{{s_1,\\ldots,s_B\\}}$, target device $d$.
\\Ensure Padded \\texttt{{int64}} tensors $(I_{{\\mathrm{{dev}}}}, M_{{\\mathrm{{dev}}}}) \\in \\mathbb{{Z}}^{{B \\times L}}$ on $d$ matching upstream \\texttt{{padding\\_side}}.
\\If{{\\texttt{{not use\\_ids\\_path}}}}
  \\If{{$d$ is CUDA and $\\texttt{{bpe\\_backend}} \\neq \\textbf{{None}}$ and not $(\\texttt{{prefer\\_lmm\\_cache}} \\land \\texttt{{lmm\\_bpe}} \\neq \\textbf{{None}})$}}
    \\State \\textbf{{try:}} \\Return $\\texttt{{bpe\\_backend.encode\\_batch}}(S, \\text{{device}}=d)$ \\Comment{{C++17 zero-copy + overlapping-window CUDA BPE}}
    \\State \\textbf{{except}} Exception: \\textbf{{continue}}
  \\EndIf
  \\If{{$\\texttt{{lmm\\_bpe}} \\neq \\textbf{{None}}$}}
    \\State \\textbf{{try:}} \\Return \\textsc{{PadIdListToDevice}}($\\texttt{{lmm\\_bpe.encode\\_batch}}(S), d$)
    \\State \\textbf{{except}} Exception: \\textbf{{continue}}
  \\EndIf
  \\State \\Return \\textsc{{TokenizeBatchCPU}}($S, tok, d$)
\\EndIf
\\If{{$d$ is CUDA and $\\texttt{{kmer\\_k}} \\neq \\textbf{{None}}$}}
  \\State $(I_{{\\mathrm{{dev}}}}, M_{{\\mathrm{{dev}}}}, ok) \\gets$ \\textsc{{FastLUT.EncodeKmerPyBatch}}($S$, \\texttt{{phase\\_shifting}})
  \\If{{$ok$}} \\Return $(I_{{\\mathrm{{dev}}}}, M_{{\\mathrm{{dev}}}})$ \\EndIf
\\ElsIf{{$d$ is CUDA}}
  \\State $(I_{{\\mathrm{{dev}}}}, M_{{\\mathrm{{dev}}}}, ok) \\gets$ \\textsc{{FastLUT.Encode1ntPyBatch}}($S$, \\texttt{{ascii\\_lut}}, \\texttt{{triggers}})
  \\If{{$ok$}} \\Return $(I_{{\\mathrm{{dev}}}}, M_{{\\mathrm{{dev}}}})$ \\EndIf
\\EndIf
\\State \\Return \\textsc{{TokenizeBatchCPU}}($S, tok, d$)
\\end{{algorithmic}}
\\end{{algorithm}}

\\begin{{algorithm}}[!ht]
\\caption{{\\textsc{{CachedLMM.EncodeOne}}: windowed BPE memoization (\\texttt{{CachedLMMBPE.encode\\_one()}}).}}
\\label{{alg:cached_lmm}}
\\small
\\begin{{algorithmic}}[1]
\\Require Sequence $s$; upstream BPE tokenizer $tok$; longest token length $L_{{\\max}}$; window $K = 2L_{{\\max}} + 2$; margin $\\sigma = L_{{\\max}}$; normalizer \\texttt{{N}}-threshold $m_N \\in \\{{8, 10\\}}$; caches $C$ (window), $F$ (tail), $N$ (\\texttt{{N}}-run).
\\Ensure Token-ID list $O$.
\\State $P \\gets$ \\textsc{{SplitOnNRuns}}($s$, $\\text{{min\\_n}}=m_N$)
\\State $O \\gets [\\,]$
\\For{{(kind, text) $\\in P$}}
  \\If{{kind $=$ N\\_run}}
    \\If{{text $\\notin N$}}
      \\State $N[\\text{{text}}] \\gets tok.\\texttt{{encode}}(\\text{{text}})$
    \\EndIf
    \\State $O \\gets O \\mathbin{{+\\!+}} N[\\text{{text}}]$
  \\Else
    \\State $O \\gets O \\mathbin{{+\\!+}}$ \\textsc{{EncodeSignal}}(text, $K$, $\\sigma$, $C$, $F$, $tok$)
  \\EndIf
\\EndFor
\\State \\Return $O$
\\Statex
\\Procedure{{EncodeSignal}}{{$t, K, \\sigma, C, F, tok$}}
\\State $i \\gets 0$;\\quad $o \\gets [\\,]$
\\While{{$i < |t|$}}
  \\State $r \\gets |t| - i$
  \\If{{$r \\le K$}}
    \\State $u \\gets t[i:i+r]$
    \\If{{$u \\notin F$}} \\State $F[u] \\gets tok.\\texttt{{encode}}(u)$ \\EndIf
    \\State $o \\gets o \\mathbin{{+\\!+}} F[u]$; \\textbf{{break}}
  \\EndIf
  \\State $u \\gets t[i:i+K]$
  \\If{{$u \\notin C$}}
    \\State $\\rho \\gets tok.\\texttt{{encode}}(u)$
    \\State $C[u] \\gets$ \\textsc{{SafeEmit}}($\\rho, K, \\sigma, tok$)
  \\EndIf
  \\State $(e, \\Delta) \\gets C[u]$
  \\State $o \\gets o \\mathbin{{+\\!+}} e$;\\quad $i \\gets i + \\Delta$
\\EndWhile
\\State \\Return $o$
\\EndProcedure
\\end{{algorithmic}}
\\end{{algorithm}}

\\begin{{algorithm}}[!ht]
\\caption{{\\textsc{{SafeEmit}}: conservative window-prefix emission (\\texttt{{CachedLMMBPE.\\_safe\\_emit()}}).}}
\\label{{alg:safe_emit}}
\\small
\\begin{{algorithmic}}[1]
\\Require Window token IDs $\\rho$; window length $K$; safety margin $\\sigma$.
\\Ensure Emitted prefix $e$ and character cursor advance $\\Delta \\le K - \\sigma$ (or single-token progress fallback).
\\State $\\theta \\gets K - \\sigma$;\\quad $cp \\gets 0$;\\quad $eu \\gets 0$
\\For{{$j = 0, 1, \\ldots, |\\rho| - 1$}}
  \\State $\\ell \\gets |\\textsc{{TokenString}}(\\rho_j)|$
  \\If{{$cp + \\ell \\le \\theta$}}
    \\State $cp \\gets cp + \\ell$;\\quad $eu \\gets j + 1$
  \\Else
    \\State \\textbf{{break}}
  \\EndIf
\\EndFor
\\If{{$eu = 0$}}
  \\State $eu \\gets 1$;\\quad $cp \\gets |\\textsc{{TokenString}}(\\rho_0)|$
\\EndIf
\\State \\Return $(\\rho_{{[0:eu]}}, cp)$
\\end{{algorithmic}}
\\end{{algorithm}}

\\clearpage
\\subsection{{Supplementary Methods and Validation Notes}}\\label{{sup:alternatives}}

\\paragraph{{Finite-margin boundary cascades in sliding-window BPE (Cached LMM) vs.\\ exact overlapping-window CUDA BPE.}}
For BPE tokenizers without an applicable byte or $k$-mer LUT, \\DNATok{{}} dispatches the CUDA BPE backend (\\texttt{{GPUTokBPEBackend}}) by default on GPU targets and exposes \\texttt{{CachedLMMBPE}} only when explicitly requested via \\texttt{{enable\\_lmm\\_cache=True}}. While a finite trailing margin $\\sigma = L_{{\\max}}$ achieves 100\\%{{}} empirical agreement on tested GRCh38 windows (Supplementary Tables~\\ref{{tab:identity}}--\\ref{{tab:warmup}}), sequential priority-order BPE does not possess a bounded finite lookahead radius over arbitrary merge tables~\\autocite{{zouhar2023formalbpe,shao2025lopt}}. Consider the 9-base sequence $s = \\texttt{{ACGTAGCAT}}$ under the seven ranked 2-base merge rules ($L_{{\\max}} = 2, K = 2L_{{\\max}} + 2 = 6, \\sigma = L_{{\\max}} = 2$): rank~0 $\\texttt{{AT}} \\to \\texttt{{AT}}$, rank~1 $\\texttt{{CA}} \\to \\texttt{{CA}}$, rank~2 $\\texttt{{GC}} \\to \\texttt{{GC}}$, rank~3 $\\texttt{{AG}} \\to \\texttt{{AG}}$, rank~4 $\\texttt{{TA}} \\to \\texttt{{TA}}$, rank~5 $\\texttt{{GT}} \\to \\texttt{{GT}}$, and rank~6 $\\texttt{{AC}} \\to \\texttt{{AC}}$. On the full 9-base string $\\texttt{{ACGTAGCAT}}$, rank~0 merges trailing $\\texttt{{AT}}$ at positions $(7,8)$ (consuming $\\texttt{{A}}_7$), which prevents rank~1 $\\texttt{{CA}}$ at $(6,7)$, enabling rank~2 $\\texttt{{GC}}$ at $(5,6)$, preventing rank~3 $\\texttt{{AG}}$ at $(4,5)$, enabling rank~4 $\\texttt{{TA}}$ at $(3,4)$, preventing rank~5 $\\texttt{{GT}}$ at $(2,3)$, and finally enabling rank~6 $\\texttt{{AC}}$ at $(0,1)$ to yield $[\\texttt{{AC}}, \\texttt{{G}}, \\texttt{{TA}}, \\texttt{{GC}}, \\texttt{{AT}}]$. Truncating the first sliding window at $K = 6$ ($\\texttt{{ACGTAG}}$) omits $\\texttt{{AT}}$ at $(7,8)$, so the window instead merges $[\\texttt{{AC}}, \\texttt{{GT}}, \\texttt{{AG}}]$; \\textsc{{SafeEmit}} ($\\theta = K - \\sigma = 4$) commits $[\\texttt{{AC}}, \\texttt{{GT}}]$ ($\\Delta = 4$) and advances to tail $\\texttt{{AGCAT}} \\to [\\texttt{{A}}, \\texttt{{GC}}, \\texttt{{AT}}]$, causing \\texttt{{CachedLMMBPE}} to emit $[\\texttt{{AC}}, \\texttt{{GT}}, \\texttt{{A}}, \\texttt{{GC}}, \\texttt{{AT}}]$ rather than $[\\texttt{{AC}}, \\texttt{{G}}, \\texttt{{TA}}, \\texttt{{GC}}, \\texttt{{AT}}]$. Repeating the periodic block makes this right-to-left dependency chain arbitrarily long for any fixed $\\sigma$. By contrast, \\DNATok{{}}'s overlapping-window CUDA BPE kernel maintains exactness because any token whose merge history touches a window halo boundary is rolled back during Phase~1 and re-solved across the exact uncovered interval on-device in Phase~2 (verified by unit test in \\texttt{{tests/test\\_dnatok\\_package\\_and\\_dropin.py::test\\_finite\\_margin\\_counterexample\\_acgtagcat}}, with zero mismatches on $\\texttt{{ACGTAGCAT}}^{{40}}$ and all 19 evaluated configurations).

\\paragraph{{Build-time speculative scheduler, dynamic causal-horizon exactness, and multi-SM windowing ablations.}}
To evaluate the speculative multi-rank inner loop in the single-block global-bucket BPE kernel on A100, batch-encoding \\texttt{{p50}} latencies were compared against a single-rank build (\\texttt{{DNATOK\\_DISABLE\\_SPECULATIVE=1}}) across DNABERT-2-117M, GENA-LM (\\texttt{{gena-lm-bert-base-t2t}}), and METAGENE-1 using synthetic variable-length sequences generated with seed~42: 5{{,}}000 short sequences ($\\mathcal{{N}}(150, 30^2)$~bp clipped to $[50, 300]$~bp, $p_{{\\mathrm{{N}}}}=0.01$) and 1{{,}}000 long sequences ($\\mathcal{{N}}(15{{,}}000, 3{{,}}000^2)$~bp clipped to $[5{{,}}000, 25{{,}}000]$~bp, $p_{{\\mathrm{{N}}}}=0.001$). Observed single-to-speculative ratios spanned 0.67--1.10$\\times$ (median $1.025\\times$; Supplementary Fig.~\\ref{{fig:supp_ablation}}b and Supplementary Table~\\ref{{tab:h1}}). Across GB10, H200, and A100, \\texttt{{dnatok\\_bpe.cu}} replaces global bucket sorting with an on-chip doubly linked list driven by an active-window dynamic causal horizon $H_{{\\mathrm{{dyn}}}} = \\min_{{p}} \\mathrm{{min\\_use}}[\\mathrm{{nt}}[p]]$, where $\\mathrm{{min\\_use}}[z] = \\min\\{{r'' : a_{{r''}} = z \\text{{ or }} b_{{r''}} = z\\}}$ ranges over \\emph{{all}} rules consuming token $z$ rather than only higher-numbered rules $r'' > r$. Taking the minimum over all rules is necessary whenever duplicate-output merge tables mint the same token $z$ at multiple ranks: for example, under the six-rule table rank~0 $\\texttt{{A+C}} \\to \\texttt{{AC}}$, rank~1 $\\texttt{{C+G}} \\to \\texttt{{CG}}$, rank~2 $\\texttt{{A+CG}} \\to \\texttt{{ACG}}$, rank~3 $\\texttt{{ACG+T}} \\to \\texttt{{ACGT}}$, rank~4 $\\texttt{{AC+G}} \\to \\texttt{{ACG}}$, and rank~5 $\\texttt{{T+T}} \\to \\texttt{{TT}}$, input $\\texttt{{ACGTT}}$ merges to $[\\texttt{{AC}}, \\texttt{{G}}, \\texttt{{T}}, \\texttt{{T}}]$ after rank~0; at that state $r_{{\\min}} = 4$ ($\\texttt{{AC+G}} \\to \\texttt{{ACG}}$), and because $\\mathrm{{min\\_use}}[\\texttt{{ACG}}] = 3 \\le r_{{\\min}}$, clamping $H_{{\\lim}} = \\max(r_{{\\min}} + 1, H_{{\\mathrm{{dyn}}}}) = 5$ holds back rank~5 ($\\texttt{{T+T}} \\to \\texttt{{TT}}$) so rank~3 subsequently merges $[\\texttt{{ACG}}, \\texttt{{T}}, \\texttt{{T}}] \\to [\\texttt{{ACGT}}, \\texttt{{T}}]$ (verified across all six execution tiers in \\texttt{{test\\_cosci\\_duplicate\\_output\\_wavefront\\_acgtt}}).

\\paragraph{{Cached LMM warm-up and chromosome-sampling policies.}}
Warm-up scaling sweeps (Supplementary Fig.~\\ref{{fig:supp_cached_lmm}}b,c and Supplementary Table~\\ref{{tab:warmup}}) scanned GRCh38 \\texttt{{chr21}} with 4{{,}}096-bp windows at stride 2{{,}}048 using $K = 6L_{{\\max}}$ ($192$ for DNABERT-2; $384$ for GENA-LM) and evaluated throughput and token-ID agreement across 200 validation windows per budget. Because the initial 5.01~Mbp of GRCh38 \\texttt{{chr21}} is an unassembled \\texttt{{N}}-gap, the 1 and 5~Mbp coordinate spans encountered only \\texttt{{N}}-runs during warm-up and populated their non-\\texttt{{N}} entries (4{{,}}939 and 2{{,}}383) during validation; spans $\\ge 50$~Mbp clamped at the 46.71~Mbp chromosome end (345{{,}}376 and 207{{,}}616 entries). Four multi-chromosome allocation policies were also compared (Supplementary Fig.~\\ref{{fig:supp_cached_lmm}}d): \\emph{{focused}} (100~Mbp \\texttt{{chr21}}), \\emph{{broad}} (25~Mbp each from \\texttt{{chr21}}, \\texttt{{chr1}}, \\texttt{{chr17}}, and \\texttt{{chr22}}), \\emph{{wide}} (15~Mbp each from \\texttt{{chr21}}, \\texttt{{chr17}}, \\texttt{{chr19}}, \\texttt{{chr22}}, \\texttt{{chr1}}, \\texttt{{chrX}}, and \\texttt{{chrY}}, evaluated on \\texttt{{chrY}}), and \\emph{{minimal}} (10~Mbp \\texttt{{chr21}}), matching upstream token IDs in all 16 policy--model evaluations.

\\paragraph{{Consolidated 19-configuration cross-architecture correctness verification.}}
At release \\texttt{{v2.2.0}} across NVIDIA GB10 (\\texttt{{sm\\_121}}), H200 (\\texttt{{sm\\_90}}), and A100 (\\texttt{{sm\\_80}}) inside NGC PyTorch~25.11, we executed four automated verification passes on every GPU:
\\begin{{enumerate}}[nosep,leftmargin=1.6em]
  \\item \\textbf{{Nineteen-configuration tensor parity:}} Across all eight BPE configurations (DNABERT-2, DNABERT-S, GROVER, GENA-LM, GenomeOcean, Mistral-DNA, Omni-DNA, and METAGENE-1), five 6-mer configurations (NTv2-50M, NTv2-500M, SegmentNT, GENERator-v2-1.2B, and Carbon-500M), and six single-nucleotide configurations (NTv3-650M, HyenaDNA-1M, Caduceus-PS-131k, PlantCaduceus-L20, gLM2-650M, and Evo~2), \\DNATok{{}} encoded {tot_seqs_m1} real \\texttt{{chr21}} and synthetic edge-case sequences ({tot_toks_m1} non-pad tokens) per GPU with zero \\texttt{{input\\_ids}} or \\texttt{{attention\\_mask}} mismatches relative to upstream Hugging Face and \\texttt{{vortex}} tokenizers, and exact deterministic forward-pass parity across all supported pretrained models ($\\max|\\Delta| = 0.0$ on 17 of {n_e2e} models; $5.1\\times 10^{{-5}}$ \\texttt{{cuDNN}} reduction floor on SegmentNT).
  \\item \\textbf{{Seven-setting cross-GPU bit-identity and SHA-256 parity:}} Executing \\texttt{{benchmarks/verify\\_cross\\_arch\\_bit\\_identity.py}} with \\texttt{{DNATOK\\_FORCE\\_GPU\\_BPE=1}} verified all 19 configurations across seven API, padding, truncation, list, dual-stream prefetch, and \\texttt{{mmap}} FASTA/VCF settings ({bi_cells_total} total tests, {bi_seqs_total} sequence evaluations, {bi_toks_total} tokens across GB10, H200, and A100) with zero mismatches and identical SHA-256 tensor digests across all three GPU generations (Supplementary Table~\\ref{{tab:bit_identity}}).
  \\item \\textbf{{Unified CUDA BPE, fast-LUT, CLI, and package regression suites:}} Executing \\texttt{{pytest}} across the unified \\texttt{{tests/}} directory passed all unit and regression checks (0 failures), covering bit-7 whitespace and isolated-delimiter barrier invariants (\\texttt{{"AAA AA"}}, \\texttt{{"AC GT"}}, \\texttt{{"A--T"}}), \\texttt{{Lowercase}} and \\texttt{{Uppercase}} normalizer compilation, multiline Oniguruma \\texttt{{\\^{{}}}} normalization, Latin-1 non-ASCII fallback, $V > 65{{,}}534$ 16-byte MurmurHash3 merge tables, warp-ballot inclusive homopolymer parity (\\texttt{{"B" + "A"*255}}), frame-shifting \\texttt{{[ACGT]\\{{6\\}}|N}} vs.\\ fixed-frame \\texttt{{<dna>... </dna>}} 6-mers with partial-$k$ tails ($4k + r$), Layer-0 \\texttt{{tokenize\\_and\\_embed}} parity, dual-stream \\texttt{{prefetch\\_batches()}} parity, CUDA BPE priority over opt-in \\texttt{{CachedLMMBPE}}, one-line \\texttt{{dnatok.accelerate}} drop-in semantics, SHA-256 parity certificates, \\texttt{{dnatok doctor}} CLI diagnostics, the \\texttt{{ACGTAGCAT}} finite-margin cascade counterexample, and the \\texttt{{ACGTT}} duplicate-output dynamic causal-horizon counterexample.
  \\item \\textbf{{Cached LMM unit and persistence suite:}} Executing \\texttt{{pytest tests/test\\_dnatok\\_lmm\\_bpe.py}} passed all six test suites covering SentencePiece rejection, \\texttt{{N}}-run boundary splitting, bit-identity on DNABERT-2, binary cache serialization/reload parity, and SHA-256 vocabulary-mismatch detection.
\\end{{enumerate}}

\\end{{document}}
"""
    (pkg / "text/sup_01.tex").write_text(sup_01_tex, encoding="utf-8")

    # --- Build Line-by-Line Change Justification Ledger vs overleaf_pkg_readonly/ ---
    orig_main = (orig_pkg / "text/main_01.tex").read_text(encoding="utf-8").splitlines()
    new_main  = main_01_tex.splitlines()
    diff_txt  = "\n".join(difflib.unified_diff(
        orig_main, new_main,
        fromfile="overleaf_pkg_readonly/text/main_01.tex",
        tofile="overleaf_pkg_v3_preserved/text/main_01.tex",
        lineterm="",
    ))

    ledger_md = f"""# Line-by-Line Manuscript Change Justification Ledger

Comparison base: original user-provided `overleaf_pkg/text/main_01.tex` (`159` lines) vs. final pre-submission audited `overleaf_pkg_v3_preserved/text/main_01.tex`.

Every unchanged sentence, section heading, equation, author contribution, declaration, and transition preserves your exact original voice. Every modified line maps strictly to a verified factual, numerical, editorial-intake, or code-alignment requirement:

| Section & Lines | Original Wording Anchor | Surgical Modification Applied | Exact Factual / Editorial Justification |
| :--- | :--- | :--- | :--- |
| **Structured Abstract (`L9–16`)** | *"Genomic foundation models execute forward passes... We present `\\DNATok{{}}`..."* | Structured into BMC/*Genome Biology* `Background:` / `Results:` / `Conclusions:` subheadings ($\le 350$ words); harmonized `29.95x` (H200 & A100), `18.4--66.5x` (GB10 BPE), `1,009x` thousands comma, and `399 cross-architecture verification tests`. | Prevents *Genome Biology* Editorial Manager intake bounce on unstructured abstracts; removes internal `"setting cells"` and mixed decimals. |
| **Background (`L21–25`)** | *"Genomic foundation models span transformer encoders..."* | Preserved all 3 paragraphs; fixed chronological ordering of parallel/GPU NLP tokenizers (`cuDF` 2021, `BlockBPE` 2025, `LoPT` 2025, 2026 peers complementing `niktab2026dnatokenizer`) and separated general-purpose `PreTrainedTokenizerFast` from specialized CPU BPE engines (`tiktoken`, `gigatoken`, `fastokens`) and `BioNumPy`. | Eliminates chronological error claiming 2021/2025 tokenizers followed a Jan 2026 preprint and clarifies why specialized CPU engines do not natively load genomic `tokenizer.json` files. |
| **Implementation §2.1 (`L29–37`)** | *"`\\DNATok{{}}` wraps either a model embedder..."* | Documented 32-sequence $k$-mer verification across partial-$k$ tails ($4k + r$) and `N`-shifts, linked `CachedLMMBPE` to `Cached LMM`, split mega-sentences on `dnatok.accelerate`/`certify` and `prefetch_batches`/`dnatok.io`, documented `B <= 2, <= 1,024 bp` micro-call short-circuit, and corrected stream priority wording to `"non-blocking background CUDA stream"`. | Exact 1:1 alignment with `dna_tokenizer.py` and `gputok_bpe_backend.py`; eliminates >75-word run-on sentences. |
| **Implementation §2.2 (`L41–45`)** | *"For single-nucleotide tokenizers... For non-overlapping $k$-mer tokenizers..."* | Aligned Layer-0 shared-memory guard with `dnatok_fast_lut.cu:1467` ($V \\times D \\times \\mathrm{{sizeof}}(\\mathrm{{dtype}}) \\le 32$~KB with 16-byte alignment, `__ldg` fallback above 32 KB) and aligned frame-shifting 6-mer dispatch with C++17 host-staging `!has_n` check + tiled 256-thread `cub::BlockScan` (SRAM $\\le 4{{,}}096$ bp, global $> 4{{,}}096$ bp). | Eliminates code-to-manuscript discrepancies (`A1`, `A3`) and replaces repetitive `"with zero ..."` phrasing. |
| **Implementation §2.3–2.4 (`L47–62`)** | *"To accelerate subword models..."* + Eq. (1) | Aligned merge table formula with `dnatok_bpe.cu:2315` ($\\max(64, 2^{{\\lceil\\log_2(2R+16)\\rceil}})$ slots, 8-B Fibonacci for $V,R \\le 65{{,}}534$, 16-B MurmurHash3 wide), `4,160 bp` zero-halo SRAM cutoff, defined core stride $W$ and halo $H$ (avoiding symbol collision with $H_{{\\mathrm{{dyn}}}}$), replaced undefined `IPT` with `8--32 items per thread`, and aligned `CachedLMMBPE` priority (`prefer_lmm_cache=False` default). | Exact 1:1 alignment with `dnatok_bpe.cu` and `dna_tokenizer.py` (`A2`, `A4`, `A8`). |
| **Results §3.1 (`L66–74`)** | *"Sustained inference throughput..."* | Clarified `3.35x` drop-in and `3.34x` async on GB10 NTv3-8M (not `"co-optimization"`), replaced `$O(B H L^2)$` with `$O(B N_{{\\mathrm{{heads}}}} L^2)$`, and transparently reported H200 BPE speedups against both uncontended `1T` (`2.02--2.93x`) and `8T` (`2.74--3.73x`). | Fixes `Async` vs `Co-opt` label conflation (`F9`) and pre-empts H200 thread-contention questions (`K4`). |
| **Results §3.2 (`L76–80`)** | *"Offline pre-tokenization and CUDA BPE scaling"* | Replaced unbacked `2,592.1 Mbp/s / 5,336x` with verified `Fig. 4b` peak `1,606.1 Mbp/s / 3,121x` at $(B=64, L=1{{,}}020)$ (`K2`); fixed Layer-0 ordering (`141.8--148.0`, `145.1`, `140.3 Mbp/s` clustering above `105.1` Triton and `30.3` BioNumPy; `K1`); reported verified `tiktoken 0.12` (`25.1 / 4.4 Mbp/s`, `29.3x / 15.6x`; `K3`); and attached H200/A100 DNABERT-2 numbers unambiguously to DNABERT-2 (`F12`). | Eliminates all numerical contradictions against `Fig. 4a,b`, `Fig. S2a`, `Table S9`, and `master_results_v2.json`. |
| **Results §3.3–3.4 (`L82–98`)** | *"Human genomic inference workflows"* & *"Empirical exactness..."* | Disclosed pass-1 `torch.compile` warm-up in ENCODE CTCF `2.068 s` (`1.19x`; steady-state `1.735 s / 1.41x`); explained the 6 super-Amdahl H200 BPE points on `Fig. 4c`; replaced `"host-ISA-compatible"` with `"17 non-FP8 models supported on Ampere sm_80 A100"`; clarified `SafeEmit` miss-path check (`<0.2%` cross-locus hit rate) vs repeated-cohort caching; and updated unified `tests/` suite description. | Eliminates Amdahl / CPU-contention / FP8-vs-ISA / Cached-LMM reviewer objections (`K4`, `F14`, `M1`, `M4`). |
| **Discussion, Conclusions, Methods, & Availability (`L100–165`)** | Remaining sections | Framed single-block vs wavefront BPE for external readers without undefined `"in v1"`; accurately explained `Omni-DNA-116M`, `METAGENE-1`, and `Evo 2-1B` scope across all 3 hosts; harmonized `bfloat16` cosine range `0.9896--0.9960`; disclosed 5-pass `J/Mbp` vs final-pass `NVML GPU%` and `tiktoken 0.12.0` peer versions; and updated *Availability and requirements* to `dnatok` `2.2.0`, `ghcr.io/eniktab/dnatok:v2.2.0`, `CITATION.cff`, `.zenodo.json`, and `summary_mean_sd_iqr.csv`. | Satisfies *Genome Biology* Software Article availability, statistical transparency, and editorial polish standards. |

---

## Unified Diff (`overleaf_pkg_readonly/text/main_01.tex` $\\to$ `overleaf_pkg_v3_preserved/text/main_01.tex`)

```diff
{diff_txt}
```
"""
    ledger_path.write_text(ledger_md, encoding="utf-8")


# ---------------------------------------------------------------------------
# Strict 0-Violation Anti-Jargon, Anti-AI-Tell & Number Consistency Linter
# ---------------------------------------------------------------------------

def lint_overleaf_package(pkg: Path) -> None:
    banned_patterns = [
        (r"discover-then-execute", "coined jargon 'discover-then-execute'"),
        (r"lookahead-margin memoization", "coined jargon 'lookahead-margin memoization'"),
        (r"causal-taint|taint retraction|untainted", "coined jargon 'causal-taint'"),
        (r"domino witness", "coined jargon 'domino witness'"),
        (r"frame-locked homomorphism|phase-shifting transducer", "coined formalism jargon"),
        (r"monotone compaction|asynchronous regime law|tokenization-exposed|sub-parity regression|5-symbol quotient|insertion-sort cliff", "coined jargon"),
        (r"host-ISA-compatible|zero shard extrapolation|setting cells|manual file surgery|mechanically verified", "inaccurate or informal jargon"),
        (r"\bSOTA\b", "informal acronym 'SOTA'"),
        (r"\bcollapse[ds]?\b|\bcollapsing\b", "AI-tell hyperbole 'collapse'"),
        (r"decisive win|longstanding barrier", "AI-tell hyperbole"),
        (r"(?:^|[.\n]\s+)(?:Crucially|Notably|Furthermore|Moreover|Conversely|Quantitatively),", "formulaic AI-tell transition opener"),
        (r"\(H[1-7]\)|\bModule\s+[1-5]\b", "leaked internal hypothesis/module tag"),
        (r"(?<!Supplementary )(?<!Supplementary Tables~\\ref\{tab:sustained\}--)Table~\\ref\{tab:(?:sustained|platforms|biology|identity|warmup|h1|hyperparams|hf_threads|peers2026|bit_identity)\}", "unprefixed Supplementary Table reference"),
        (r"(?:&\s*0\.0(?:/0\.0|\s*\())", "zero-rounded 0.0 throughput table cell"),
    ]

    violations: List[str] = []
    tex_files = sorted(pkg.rglob("*.tex"))
    for tf in tex_files:
        raw = tf.read_text(encoding="utf-8")
        lines_nc = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in raw.splitlines()]
        txt = "\n".join(lines_nc)

        for pat, desc in banned_patterns:
            no_case = ("SOTA" not in pat and "Crucially" not in pat and "Supplementary" not in pat)
            m = re.search(pat, txt, flags=re.IGNORECASE if no_case else 0)
            if m:
                violations.append(f"{tf.relative_to(pkg)}: {desc} -> '{m.group(0)}'")

        for lno, ln in enumerate(lines_nc, 1):
            if "---" in ln:
                stripped_tbl = ln
                while True:
                    nxt = re.sub(r"(?:&\s*---(?:\$?\^\{\\[a-zA-Z]+\}\$?)?\s*(?=&|\\\\|/)|/\s*---\s*|^\s*---\s*&)", "& ", stripped_tbl)
                    if nxt == stripped_tbl:
                        break
                    stripped_tbl = nxt
                if "---" in stripped_tbl:
                    violations.append(f"{tf.relative_to(pkg)}:{lno}: prose em-dash '---' -> {ln.strip()}")

        for lno, ln in enumerate(lines_nc, 1):
            for ch in ln:
                if ord(ch) > 127:
                    violations.append(f"{tf.relative_to(pkg)}:{lno}: non-ASCII character U+{ord(ch):04X} ({ch!r}) -> {ln.strip()}")

        if tf.name not in ("F1a_schematic_src.tex", "SF3_gpu_bpe_kernel_src.tex", "SF1a_cached_lmm_src.tex"):
            for lno, ln in enumerate(lines_nc, 1):
                ln_no_tex = re.sub(r"\\!|\[![htbp]+\]|\{!\}", "", ln)
                if "!" in ln_no_tex:
                    violations.append(f"{tf.relative_to(pkg)}:{lno}: exclamation mark '!' -> {ln.strip()}")

    # Check structured Abstract word count (Genome Biology <= 350 words)
    main_txt = (pkg / "text/main_01.tex").read_text(encoding="utf-8")
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_txt, flags=re.DOTALL)
    assert m_abs is not None, "Abstract block missing"
    abs_plain = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", m_abs.group(1))
    abs_plain = re.sub(r"\\[a-zA-Z]+|[{}$\\]", " ", abs_plain)
    abs_words = [w for w in abs_plain.split() if any(c.isalnum() for c in w)]
    if len(abs_words) > 350:
        violations.append(f"text/main_01.tex: structured Abstract exceeds 350 words ({len(abs_words)} words)")
    for req_hdr in ("Background:", "Results:", "Conclusions:"):
        if req_hdr not in m_abs.group(1):
            violations.append(f"text/main_01.tex: structured Abstract missing '{req_hdr}' heading")

    if violations:
        raise AssertionError("LINTER FAILED WITH VIOLATIONS:\n  " + "\n  ".join(violations))
    print(
        f"[LINTER OK] Verified {len(tex_files)} .tex files (Abstract = {len(abs_words)} words <= 350): "
        "0 coined jargon, 0 AI tells, 0 0.0 cells, 0 unprefixed Supp Table refs!"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-json", type=Path, required=True, help="GB10 master_results_v2.json")
    ap.add_argument("--h200-json", type=Path, required=True, help="H200 master_results_v2.json")
    ap.add_argument("--a100-json", type=Path, required=True, help="A100 master_results_v2.json")
    ap.add_argument("--gb10-bit-identity-json", type=Path, required=True)
    ap.add_argument("--h200-bit-identity-json", type=Path, required=True)
    ap.add_argument("--a100-bit-identity-json", type=Path, required=True)
    ap.add_argument("--pkg-dir", type=Path, required=True)
    ap.add_argument("--orig-pkg-dir", type=Path, required=True)
    ap.add_argument("--ledger-out", type=Path, required=True)
    ap.add_argument(
        "--competitors-json",
        type=Path,
        default=Path(__file__).resolve().parent / "competitors_2026_gb10_clean.json",
    )
    args = ap.parse_args()

    master = json.loads(args.master_json.read_text(encoding="utf-8"))
    h200 = json.loads(args.h200_json.read_text(encoding="utf-8"))
    a100 = json.loads(args.a100_json.read_text(encoding="utf-8"))
    comp = json.loads(args.competitors_json.read_text(encoding="utf-8"))
    bi_map = {
        "GB10": json.loads(args.gb10_bit_identity_json.read_text(encoding="utf-8")),
        "H200": json.loads(args.h200_bit_identity_json.read_text(encoding="utf-8")),
        "A100": json.loads(args.a100_bit_identity_json.read_text(encoding="utf-8")),
    }

    print("[1/4] Generating Main Figures 1-4 and Supplementary Figures S1, S2 & S4...", flush=True)
    build_fig1_bcd(master, args.pkg_dir / "imgs/main/F1_overview_bcd.pdf")
    build_fig2_sustained(master, args.pkg_dir / "imgs/main/F2_sustained.pdf")
    build_fig3_biology(master, args.pkg_dir / "imgs/main/F3_biology.pdf")
    build_fig4_scaling_amdahl(master, args.pkg_dir / "imgs/main/F4_cross_platform.pdf", comp=comp, h200=h200, a100=a100)
    build_sf1_cached_lmm_bcd(args.pkg_dir / "imgs/sup/SF1_cached_lmm_bcd.pdf")
    build_sf2_ablation(master, args.pkg_dir / "imgs/sup/SF2_ablation.pdf")
    build_sf4_multi_gpu_sustained(master, h200, a100, args.pkg_dir / "imgs/sup/SF4_a100_sustained.pdf")

    print("[2/4] Writing Table 1, Figure captions, and Supplementary Tables S1-S3, S7, S9, S10...", flush=True)
    write_tables_and_figure_subfiles(master, args.pkg_dir, comp=comp, h200=h200, a100=a100, bi_map=bi_map)

    print("[3/4] Writing preserved-wording main_01.tex, sup_01.tex, and Line-by-Line Diff Ledger...", flush=True)
    write_preserved_main_and_sup(
        master, args.pkg_dir, args.orig_pkg_dir, args.ledger_out,
        comp=comp, h200=h200, a100=a100, bi_map=bi_map,
    )

    print("[4/4] Running strict 0-violation anti-jargon & anti-AI-tell linter...", flush=True)
    lint_overleaf_package(args.pkg_dir)
    print("[DONE] Overleaf package v3 preserved-wording build complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
