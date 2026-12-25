#!/usr/bin/env python3
"""Render the 5-figure Nature-Methods main set from the per-panel CSVs.

Reads results_local/figure_data/*.csv (produced by extract_figure_data.py)
and writes one PDF per main-text figure. Missing CSVs draw a placeholder
panel so the script can still produce a complete figure layout.

Usage:
    python benchmarks/make_figures_v3.py \\
        --figure-data results_local/figure_data \\
        --out-dir     results_local/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ----------------------------------------------------------- style helpers
#
# Nature figure specification (research-figure-guide.nature.com,
# 2025-2026 author guidelines):
#  - sans-serif typeface, preferably Helvetica or Arial
#  - panel labels 8 pt bold lowercase a, b, c (upright)
#  - all other text 5-7 pt (we use 7 pt by default, 6 pt for dense)
#  - single column 89 mm (~3.5 in); double column 183 mm (~7.2 in)
#  - photographic images 300+ dpi; line art via vector PDF
#  - colour-blind accessible palette; avoid red/green for contrast
#
# Palette is the Wong (2011) Nature Methods "Color blindness" 8-colour
# colourblind-safe set, exactly as Nature recommends.

# Nature page widths in inches
ONE_COL = 3.5    # 89 mm
TWO_COL = 7.2    # 183 mm

# Wong (2011) Nature Methods colour-blind-safe palette
WONG_BLACK    = "#000000"
WONG_ORANGE   = "#E69F00"
WONG_SKYBLUE  = "#56B4E9"
WONG_GREEN    = "#009E73"
WONG_YELLOW   = "#F0E442"
WONG_BLUE     = "#0072B2"
WONG_VERMIL   = "#D55E00"
WONG_PURPLE   = "#CC79A7"

# Role assignments — keep stable across all figures
COLOR_HF     = WONG_BLUE       # baseline
COLOR_DNATOK = WONG_ORANGE     # our method (highest contrast vs blue,
                                # works in greyscale and for both common
                                # CVD types — deuteranopia + protanopia)
COLOR_LMM    = WONG_GREEN      # cached LMM (third tier)
COLOR_NATIVE = WONG_PURPLE     # native variant (fourth tier)


def apply_nm_style():
    """Apply Nature-Methods-compatible matplotlib rcParams.

    Tries to layer SciencePlots' 'nature' + 'science' styles when
    available (they encode Nature's exact font and tick conventions),
    then overrides with the Wong colour cycle and panel-label sizing
    Nature requires."""
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "nature"])
    except Exception:
        pass

    mpl.rcParams.update({
        # Fonts: Nature requires sans-serif Helvetica/Arial.
        # We disable LaTeX text rendering — scienceplots enables it by
        # default but it breaks on `&`, requires a full LaTeX install,
        # and inflates fonts. PDF/PS fonttype 42 below already embeds
        # TrueType subsets which is what Nature production wants.
        "text.usetex":      False,
        # Font order: Arial / Helvetica are the Nature-preferred faces;
        # Liberation Sans and Nimbus Sans are the metric-compatible Helvetica
        # substitutes shipped on most Linux systems (this machine has both);
        # DejaVu Sans is the final fall-back. matplotlib will pick the first
        # one it can resolve from this list at draw time.
        "font.family":      "sans-serif",
        "font.sans-serif":  ["Arial", "Helvetica", "Liberation Sans",
                              "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",

        # Text sizes: Nature limit is 5--7 pt body, 8 pt bold panels.
        "font.size":        7,
        "axes.titlesize":   7,
        "axes.labelsize":   7,
        "xtick.labelsize":  6,
        "ytick.labelsize":  6,
        "legend.fontsize":  6,

        # Line widths (Nature: thin 0.5 pt axes; thicker data lines)
        "axes.linewidth":   0.5,
        "grid.linewidth":   0.4,
        "lines.linewidth":  1.0,
        "lines.markersize": 3,

        # Spines off the top/right per Nature convention
        "axes.spines.top":   False,
        "axes.spines.right": False,

        # Embed TrueType fonts (Nature production requires this)
        "pdf.fonttype": 42,
        "ps.fonttype":  42,

        # Colour cycle: Wong palette
        "axes.prop_cycle": mpl.cycler(color=[
            WONG_BLUE, WONG_ORANGE, WONG_GREEN, WONG_VERMIL,
            WONG_PURPLE, WONG_SKYBLUE, WONG_YELLOW, WONG_BLACK,
        ]),
    })


def panel_label(ax, label):
    # Nature: 8 pt bold, upright, lowercase a/b/c — positioned outside
    # the axes top-left.
    ax.text(-0.18, 1.05, label, transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="top", ha="left")


def placeholder(ax, title, src):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.text(0.5, 0.55, title, ha="center", va="center",
            transform=ax.transAxes, fontsize=8, fontstyle="italic", color="0.4")
    ax.text(0.5, 0.32, f"({src})", ha="center", va="center",
            transform=ax.transAxes, fontsize=6, color="0.55")


def load_csv(path: Path):
    if not path.exists(): return None
    try:
        df = pd.read_csv(path)
        return df if not df.empty else None
    except Exception:
        return None


# ----------------------------------------------------------- Figure 1

def fig1_overview(figure_data: Path, out_dir: Path):
    """Render panels b, c, d of Figure 1 only.

    Panel a (the architecture schematic) is produced separately in
    `Fig1a_schematic.tex` (TikZ) and composed alongside this PDF via
    subcaption in the main paper.
    """
    fig = plt.figure(figsize=(TWO_COL, 2.8))
    gs  = fig.add_gridspec(1, 3, wspace=0.55)

    # ---- b: GPU util HF vs DNAtok
    ax_b = fig.add_subplot(gs[0, 0])
    panel_label(ax_b, "b")
    df = load_csv(figure_data / "figure1_panel_b_gpu_util.csv")
    if df is not None:
        x = np.arange(len(df))
        w = 0.4
        ax_b.bar(x - w/2, df["gpu_util_hf"],     w, color=COLOR_HF,     label="HF")
        ax_b.bar(x + w/2, df["gpu_util_dnatok"], w, color=COLOR_DNATOK, label="DNAtok")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(df["family"], rotation=30, ha="right", fontsize=6)
        ax_b.set_ylabel("GPU utilisation (%)")
        ax_b.set_ylim(0, 108)
        ax_b.axhline(95, color="grey", lw=0.4, ls="--")
        ax_b.set_title("Sustained GPU utilisation", fontsize=7)
    else:
        placeholder(ax_b, "GPU util per model: HF vs DNAtok", "RR1")

    # ---- c: speedup × util gain bubble
    ax_c = fig.add_subplot(gs[0, 1])
    panel_label(ax_c, "c")
    df = load_csv(figure_data / "figure1_panel_c_bubble.csv")
    if df is not None:
        sizes = pd.to_numeric(df["window_bp"], errors="coerce").fillna(1024) / 10
        sc = ax_c.scatter(df["speedup"], df["gpu_util_gain"],
                          s=sizes.clip(20, 250), c=COLOR_DNATOK,
                          alpha=0.65, edgecolors="black", linewidth=0.5)
        ax_c.axvline(1, color="grey", lw=0.5, ls="--")
        ax_c.axhline(0, color="grey", lw=0.5, ls="--")
        ax_c.set_xscale("log")
        ax_c.set_xlabel("End-to-end speedup × HF (log)")
        ax_c.set_ylabel("GPU-utilisation gain (pp)")
        ax_c.set_title("Speedup vs utilisation gain", fontsize=7, pad=12)
        # Manually offset overlapping labels — group cluster-near (1.0, 0)
        # tied BPE models into one annotation, separate the outliers.
        cluster_keys = ("DNABERT-2", "GENA-LM", "METAGENE-1",
                        "Evo2-1B",  "Evo2-7B")
        cluster_rows = df[df["family"].isin(cluster_keys)]
        outlier_rows = df[~df["family"].isin(cluster_keys)]
        offsets = {
            # family -> (dx_pts, dy_pts, ha)
            "NTv3-8M":  (-6,  -2, "right"),
            "HyenaDNA": ( 4,   2, "left"),
            "NTv2-50M": ( 4,   2, "left"),
        }
        for _, r in outlier_rows.iterrows():
            dx, dy, ha = offsets.get(r["family"], (4, 4, "left"))
            ax_c.annotate(r["family"], (r["speedup"], r["gpu_util_gain"]),
                          fontsize=5, color="0.25", ha=ha,
                          xytext=(dx, dy), textcoords="offset points")
        if not cluster_rows.empty:
            # Place a single label for the tied cluster
            cx = float(cluster_rows["speedup"].median())
            cy = float(cluster_rows["gpu_util_gain"].median())
            ax_c.annotate("DNABERT-2, GENA-LM,\nMETAGENE-1, Evo2-1B/7B",
                          (cx, cy), fontsize=5, color="0.25",
                          xytext=(6, -10), textcoords="offset points",
                          ha="left", va="top")
    else:
        placeholder(ax_c, "Bubble: speedup vs util gain", "RR1")

    # ---- d: pre-tokenisation throughput
    ax_d = fig.add_subplot(gs[0, 2])
    panel_label(ax_d, "d")
    df = load_csv(figure_data / "figure1_panel_d_pretok.csv")
    if df is not None:
        x = np.arange(len(df))
        w = 0.4
        ax_d.bar(x - w/2, df["hf_mbp_per_s"],     w, color=COLOR_HF,     label="HF")
        ax_d.bar(x + w/2, df["dnatok_mbp_per_s"], w, color=COLOR_DNATOK, label="DNAtok")
        ax_d.set_xticks(x)
        ax_d.set_xticklabels(df["configuration"], rotation=30, ha="right", fontsize=6)
        ax_d.set_ylabel("Throughput (Mbp/s)")
        ax_d.set_yscale("log")
        ax_d.set_title("Pre-tokenisation throughput", fontsize=7)
    else:
        placeholder(ax_d, "Pre-tok throughput per family", "RR2")

    # Single shared HF/DNAtok legend at the top of the figure (no overlap
    # with any individual panel title).
    legend_handles = [
        mpatches.Patch(color=COLOR_HF,     label="HF"),
        mpatches.Patch(color=COLOR_DNATOK, label="DNAtok"),
    ]
    fig.legend(handles=legend_handles, loc="upper center",
               bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False,
               fontsize=7, handlelength=1.2, columnspacing=1.4)

    # NB: no \suptitle — the LaTeX figure caption supplies the title.
    out = out_dir / "Fig1_bcd.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


# ----------------------------------------------------------- Figure 2

def fig2_sustained(figure_data: Path, out_dir: Path):
    """Fig 2 — denser layout.

    Panel a: normalised wall-clock breakdown for all 8 models in one
    plot. Each model has two stacked bars (HF | DNAtok), each
    normalised so HF total = 1; tokenisation share in blue, forward
    share in orange. Shows the bottleneck collapse across the whole
    benchmark in one glance.
    Panel b: envelope of DNAtok speedup vs DNAtok GPU utilisation.
    """
    fig = plt.figure(figsize=(TWO_COL, 3.2))
    gs  = fig.add_gridspec(1, 2, wspace=0.32, width_ratios=[1.6, 1.0])

    df = load_csv(figure_data / "figure2_panel_a_through_d.csv")

    # ---- a: normalised wall-clock breakdown (all 8 models in one plot)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a")
    if df is not None:
        # Sort models by HF tokenisation share descending (most
        # bottleneck-bound first)
        df = df.copy()
        df["hf_total"] = df["tok_s_hf"] + df["fwd_s_hf"]
        df = df.sort_values("speedup_total", ascending=False).reset_index(drop=True)

        n = len(df)
        x = np.arange(n)
        w = 0.36

        hf_tok_frac = df["tok_s_hf"] / df["hf_total"]
        hf_fwd_frac = df["fwd_s_hf"] / df["hf_total"]
        # DNAtok bar height = 1 / speedup; tok/fwd shares within it
        dt_total_frac = 1.0 / df["speedup_total"]
        dt_tot = df["tok_s_dnatok"] + df["fwd_s_dnatok"]
        dt_tok_frac = (df["tok_s_dnatok"] / dt_tot) * dt_total_frac
        dt_fwd_frac = (df["fwd_s_dnatok"] / dt_tot) * dt_total_frac

        # HF bars (left of each pair)
        ax_a.bar(x - w/2, hf_tok_frac, w, color=COLOR_HF,
                 label="HF tokenise")
        ax_a.bar(x - w/2, hf_fwd_frac, w, bottom=hf_tok_frac,
                 color=WONG_SKYBLUE, label="HF forward", alpha=0.7)

        # DNAtok bars (right of each pair)
        ax_a.bar(x + w/2, dt_tok_frac, w, color=COLOR_DNATOK,
                 label="DNAtok tokenise")
        ax_a.bar(x + w/2, dt_fwd_frac, w, bottom=dt_tok_frac,
                 color=WONG_YELLOW, label="DNAtok forward", alpha=0.7)

        # Speedup annotation above the TALLER of the two stacked bars
        # (DNAtok can exceed HF when speedup < 1, e.g. GENA-LM at 0.7×).
        for xi, spd in zip(x, df["speedup_total"]):
            hf_top = hf_tok_frac.iloc[xi] + hf_fwd_frac.iloc[xi]
            dt_top = dt_tok_frac.iloc[xi] + dt_fwd_frac.iloc[xi]
            top = max(hf_top, dt_top, 1.0)
            ax_a.text(xi, top + 0.03, f"{spd:.1f}×",
                      ha="center", va="bottom",
                      fontsize=6, fontweight="bold",
                      color=COLOR_DNATOK)

        ax_a.set_xticks(x)
        labels = [c.split(" @ ")[0] for c in df["configuration"]]
        ax_a.set_xticklabels(labels, rotation=30, ha="right", fontsize=6)
        ax_a.set_ylabel("Wall-clock (normalised: HF = 1)")
        ax_a.axhline(1, color="grey", lw=0.4, ls="--")
        # Legend below the x-axis to avoid overlap with full-height bars
        ax_a.legend(fontsize=5, loc="upper center",
                    bbox_to_anchor=(0.5, -0.32),
                    ncol=4, frameon=False, columnspacing=0.8,
                    handlelength=1.2, handletextpad=0.4)
        ax_a.set_ylim(0, 1.55)
        ax_a.set_title("Tokenisation collapse across 8 models "
                       "(bars normalised to HF total)", fontsize=7)
    else:
        placeholder(ax_a, "Cross-model tok+fwd breakdown", "RR1")

    # ---- b: envelope (speedup vs DNAtok GPU util)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_b, "b")
    df_e = load_csv(figure_data / "figure2_panel_e_envelope.csv")
    if df_e is not None:
        ax_b.scatter(df_e["speedup"], df_e["dnatok_gpu_util_mean"],
                     s=40, c=COLOR_DNATOK, alpha=0.75,
                     edgecolors="black", linewidth=0.4)
        ax_b.axvline(1, color="grey", lw=0.4, ls="--")
        ax_b.axhline(95, color="grey", lw=0.4, ls="--")
        ax_b.set_xscale("log")
        ax_b.set_xlabel("End-to-end speedup × HF (log)")
        ax_b.set_ylabel("DNAtok GPU utilisation (%)")
        ax_b.set_ylim(0, 105)
        # Anti-collision: manually offset labels for known clusters.
        # Evo2-1B + Evo2-7B + METAGENE-1 cluster near (1.0, ~95)
        cluster_keys = {"Evo2-1B", "Evo2-7B", "METAGENE-1"}
        for _, r in df_e.iterrows():
            label = r["configuration"].split(" @ ")[0]
            if label in cluster_keys:
                continue  # handled below as a single grouped label
            ax_b.annotate(label,
                          (r["speedup"], r["dnatok_gpu_util_mean"]),
                          fontsize=5, color="0.25",
                          xytext=(4, 4), textcoords="offset points")
        cluster_rows = df_e[df_e["configuration"].apply(
            lambda c: c.split(" @ ")[0] in cluster_keys)]
        if not cluster_rows.empty:
            cx = float(cluster_rows["speedup"].median())
            cy = float(cluster_rows["dnatok_gpu_util_mean"].median())
            ax_b.annotate("Evo2-1B / Evo2-7B / METAGENE-1",
                          (cx, cy),
                          fontsize=5, color="0.25",
                          xytext=(8, -2), textcoords="offset points",
                          ha="left", va="center")
        ax_b.set_title("Max-batch envelope", fontsize=7)
    else:
        placeholder(ax_b, "Envelope: speedup vs GPU util", "RR1")

    out = out_dir / "Fig2_sustained.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


# ----------------------------------------------------------- Figure 3

def fig3_cached_lmm(figure_data: Path, out_dir: Path):
    fig = plt.figure(figsize=(TWO_COL, 6.4))
    gs  = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.5)

    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a")
    ax_a.set_title("Cached safe-margin LMM-BPE")
    placeholder(ax_a, "Algorithm schematic", "(TikZ overlay)")

    # ---- b: identity matrix heatmap
    ax_b = fig.add_subplot(gs[0, 1:])
    panel_label(ax_b, "b")
    df = load_csv(figure_data / "figure3_panel_b_identity_matrix.csv")
    if df is not None:
        pivot = df.pivot_table(index="model", columns="chromosome",
                               values="identity_rate", aggfunc="mean")
        im = ax_b.imshow(pivot.values, cmap="Greens", vmin=0.99, vmax=1.0, aspect="auto")
        ax_b.set_xticks(np.arange(len(pivot.columns)))
        ax_b.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=6)
        ax_b.set_yticks(np.arange(len(pivot.index)))
        ax_b.set_yticklabels(pivot.index, fontsize=7)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax_b.text(j, i, f"{v:.2f}", ha="center", va="center",
                              fontsize=5, color="black" if v < 0.999 else "white")
        ax_b.set_title("Bit-identity vs HF reference (n=56 cells)", fontsize=8)
        plt.colorbar(im, ax=ax_b, fraction=0.025, shrink=0.7, label="identity")
    else:
        placeholder(ax_b, "56-cell identity heatmap", "RR4a")

    # ---- c: cache size vs warm-up
    ax_c = fig.add_subplot(gs[1, 0])
    panel_label(ax_c, "c")
    df = load_csv(figure_data / "figure3_panel_d_warmup.csv")
    if df is not None:
        for model, sub in df.groupby("model"):
            sub = sub.sort_values("warmup_mbp")
            ax_c.plot(sub["warmup_mbp"], sub["cache_size"], marker="o",
                      label=model, linewidth=1)
        ax_c.set_xlabel("Warm-up corpus (Mbp)")
        ax_c.set_ylabel("Cache entries")
        ax_c.set_xscale("log")
        ax_c.set_yscale("log")
        ax_c.legend(fontsize=6)
        ax_c.set_title("Cache growth with warm-up", fontsize=8)
    else:
        placeholder(ax_c, "Cache size vs warm-up corpus", "RR4c")

    # ---- d: warm-up throughput
    ax_d = fig.add_subplot(gs[1, 1])
    panel_label(ax_d, "d")
    if df is not None:
        for model, sub in df.groupby("model"):
            sub = sub.sort_values("warmup_mbp")
            ax_d.plot(sub["warmup_mbp"], sub["throughput_mbp_per_s"],
                      marker="s", label=model, linewidth=1)
        ax_d.set_xlabel("Warm-up corpus (Mbp)")
        ax_d.set_ylabel("Throughput (Mbp/s)")
        ax_d.set_xscale("log")
        ax_d.legend(fontsize=6)
        ax_d.set_title("Throughput vs warm-up", fontsize=8)
    else:
        placeholder(ax_d, "Warm-up throughput", "RR4c")

    # ---- e: breadth-focus tradeoff
    ax_e = fig.add_subplot(gs[1, 2])
    panel_label(ax_e, "e")
    df = load_csv(figure_data / "figure3_panel_e_breadth.csv")
    if df is not None:
        for model, sub in df.groupby("model"):
            ax_e.scatter(sub["speedup_warmup_chrom"], sub["speedup_held_out_chrom"],
                         s=40, label=model, alpha=0.8, edgecolors="black", linewidth=0.4)
            for _, r in sub.iterrows():
                ax_e.annotate(r["warmup_policy"],
                              (r["speedup_warmup_chrom"], r["speedup_held_out_chrom"]),
                              fontsize=5, color="0.3",
                              xytext=(3, 3), textcoords="offset points")
        m = max(df["speedup_warmup_chrom"].max(), df["speedup_held_out_chrom"].max(), 1.2)
        ax_e.plot([0, m], [0, m], "--", color="grey", linewidth=0.4)
        ax_e.set_xlabel("Speedup on warm-up chrom")
        ax_e.set_ylabel("Speedup on held-out chrom")
        ax_e.legend(fontsize=6, loc="lower right")
        ax_e.set_title("Cache breadth-vs-focus", fontsize=8)
    else:
        placeholder(ax_e, "Breadth-focus tradeoff", "RR4c")

    fig.suptitle("Fig. 3 | Cached safe-margin LMM-BPE: bit-identity and warm-up",
                 fontsize=10, y=1.00)
    out = out_dir / "Fig3_cached_lmm.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


# ----------------------------------------------------------- Figure 4

def fig4_biology(figure_data: Path, out_dir: Path):
    fig = plt.figure(figsize=(TWO_COL, 6.6))
    gs  = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.45)

    df = load_csv(figure_data / "figure4_panels.csv")
    cases_seq = ["ntv3", "dnabert2", "evo2_clinvar", "evo2_7b"]
    case_titles = {
        "ntv3":         "NTv3 chr21 tiling (a)",
        "dnabert2":     "DNABERT-2 CTCF (b)",
        "evo2_clinvar": "Evo2-1B ClinVar SNVs (c)",
        "evo2_7b":      "Evo2-7B chr19 8 kbp (d)",
    }

    labels = ["a", "b", "c", "d"]
    for i, key in enumerate(cases_seq):
        r, c = divmod(i, 2)
        ax = fig.add_subplot(gs[r, c])
        panel_label(ax, labels[i])
        if df is not None:
            sub = df[df["case_study"] == key]
            if not sub.empty:
                rec = sub.iloc[0]
                tok = [rec["tok_time_hf_s"], rec["tok_time_dnatok_s"]]
                fwd = [rec["fwd_time_hf_s"], rec["fwd_time_dnatok_s"]]
                x   = ["HF", "DNAtok"]
                ax.bar(x, tok, color=COLOR_HF,    label="Tokenisation")
                ax.bar(x, fwd, bottom=tok, color=COLOR_DNATOK, label="Forward")
                tot = [t + f for t, f in zip(tok, fwd)]
                for xi, ti in zip(x, tot):
                    ax.text(xi, ti, f" {ti:.2f}s", ha="center",
                            va="bottom", fontsize=6)
                # Title carries the speedup result — eliminates the overlap
                # between the corner annotation and the bar value labels.
                ax.set_title(
                    f"{case_titles[key]}\n"
                    f"{rec['e2e_speedup']:.2f}× E2E · tok ×{rec['tok_speedup']:.1f}",
                    fontsize=7)
                if i == 0:
                    # Legend OUTSIDE the axes on the left so it doesn't
                    # sit on the tall blue HF bar.
                    ax.legend(fontsize=6, frameon=False,
                              loc="upper right",
                              bbox_to_anchor=(-0.28, 1.0))
                ax.set_ylabel("Wall time (s)")
                # Headroom for value labels
                ax.set_ylim(0, max(tot) * 1.12)
                continue
        placeholder(ax, "Stacked tok + fwd time", "RR3")
        ax.set_title(case_titles[key], fontsize=7)

    # Panel e: tok-speedup vs e2e-speedup landscape
    ax_e = fig.add_subplot(gs[:, 2])
    panel_label(ax_e, "e")
    if df is not None:
        ax_e.scatter(df["tok_speedup"], df["e2e_speedup"],
                     s=80, c=COLOR_DNATOK, alpha=0.7, edgecolors="black", linewidth=0.5)
        # Hand-tuned per-case label offsets to avoid stacking on the
        # forward-bound tie band near y=1. Match by case_study slug.
        # All labels extend RIGHT from their markers; vertical stagger only.
        # Evo2-1B is at x=65.9, Evo2-7B at x=37.9 — distinct x positions.
        case_offsets = {
            "ntv3":         (-6,  -8, "right", "top"),
            "dnabert2":     ( 8,   6, "left",  "bottom"),
            "evo2_clinvar": ( 8,  10, "left",  "bottom"),
            "evo2_7b":      ( 8, -10, "left",  "top"),
        }
        for _, rr in df.iterrows():
            label = rr["configuration"].split(" @ ")[0]
            dx, dy, ha, va = case_offsets.get(
                rr["case_study"], (4, 4, "left", "bottom"))
            ax_e.annotate(label, (rr["tok_speedup"], rr["e2e_speedup"]),
                          fontsize=6, color="0.25", ha=ha, va=va,
                          xytext=(dx, dy), textcoords="offset points")
        ax_e.axhline(1, color="grey", linewidth=0.4, linestyle="--")
        ax_e.set_xscale("log")
        ax_e.set_xlabel("Tokenisation speedup (log)")
        ax_e.set_ylabel("End-to-end speedup")
        ax_e.set_title("Tokenisation vs end-to-end speedup", fontsize=7)
    else:
        placeholder(ax_e, "Per-case speedup landscape", "RR3")

    fig.suptitle("Fig. 3 | End-to-end biological case studies",
                 fontsize=10, y=1.00)
    out = out_dir / "Fig3_biology.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


# ----------------------------------------------------------- Figure 4
#  (cross-platform + bit-identity — replaces old Fig 5; old Fig 3
#  Cached LMM is now Supp Fig S1; ablations are Supp Fig S2)

def fig4_cross_platform(figure_data: Path, out_dir: Path):
    """Fig 4 — cross-platform speedup + regime classification.

    Two dense data panels (no schematic): per-(model × platform)
    speedup on the left, and a regime classification on the right
    showing how speedup depends on the HF tokenisation-time share.
    Bit-identity moves to Supp Fig S3 (binary pass/fail compliance).
    """
    fig = plt.figure(figsize=(TWO_COL, 3.0))
    gs  = fig.add_gridspec(1, 2, wspace=0.42, width_ratios=[1.05, 1.0])

    # ---- a: cross-platform speedup (grouped bars)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a")
    df = load_csv(figure_data / "figure5_panel_a_platforms.csv")
    if df is not None:
        pivot = df.pivot_table(index="configuration", columns="platform",
                               values="speedup", aggfunc="mean")
        plat_colors = {"H200": COLOR_HF, "A100": COLOR_DNATOK, "GB10": COLOR_LMM}
        colors = [plat_colors.get(p, "grey") for p in pivot.columns]
        pivot.plot.bar(ax=ax_a, color=colors, width=0.7, legend=True)
        ax_a.set_yscale("log")
        ax_a.set_ylabel("Pre-tokenisation speedup × HF (log)")
        ax_a.legend(fontsize=6, frameon=False, title="")
        ax_a.set_xticklabels(pivot.index, rotation=30, ha="right", fontsize=6)
        ax_a.axhline(1, color="grey", lw=0.4, ls="--")
        ax_a.set_title("Cross-platform reproducibility", fontsize=8)
    else:
        placeholder(ax_a, "H200 / A100 / GB10 cross-platform", "RR5")

    # ---- b: regime classification
    #   x = HF tokenisation-time share of total = tok / (tok + fwd)
    #   y = DNAtok end-to-end speedup (log)
    #   This shows the unified story: high tok-share regimes win big;
    #   forward-bound regimes tie.
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_b, "b")
    rows = []
    sus = load_csv(figure_data / "figure2_panel_a_through_d.csv")
    if sus is not None:
        for _, r in sus.iterrows():
            tok_share = r["tok_s_hf"] / max(r["tok_s_hf"] + r["fwd_s_hf"], 1e-9)
            rows.append({"label": r["configuration"].split(" @ ")[0],
                         "tok_share": tok_share * 100,
                         "speedup":   r["speedup_total"],
                         "src":       "sustained"})
    bio = load_csv(figure_data / "figure4_panels.csv")
    if bio is not None:
        for _, r in bio.iterrows():
            tok_share = r["tok_time_hf_s"] / max(
                r["tok_time_hf_s"] + r["fwd_time_hf_s"], 1e-9)
            rows.append({"label": r["configuration"].split(" ")[0],
                         "tok_share": tok_share * 100,
                         "speedup":   r["e2e_speedup"],
                         "src":       "biology"})
    if rows:
        import pandas as _pd
        rdf = _pd.DataFrame(rows)
        # Two markers by source
        for src, marker, alpha in [("sustained", "o", 0.75),
                                    ("biology",   "s", 0.85)]:
            sub = rdf[rdf["src"] == src]
            ax_b.scatter(sub["tok_share"], sub["speedup"],
                         marker=marker, s=40,
                         c=COLOR_DNATOK, alpha=alpha,
                         edgecolors="black", linewidth=0.4,
                         label="Sustained (max batch)" if src == "sustained"
                               else "Biology case study")
        # Label strategy: collapse the forward-bound tied-tie cluster
        # (tok_share < 15% AND 0.9 < speedup < 1.15) into one annotation;
        # de-duplicate labels that appear in both sustained and biology rows.
        rdf["tied"] = ((rdf["tok_share"] < 15)
                       & (rdf["speedup"] > 0.9)
                       & (rdf["speedup"] < 1.15))
        outliers = rdf[~rdf["tied"]].copy()
        outliers = outliers.drop_duplicates(subset="label", keep="first")
        label_offsets = {
            # label -> (dx_pts, dy_pts, ha, va)
            "NTv3-8M":    (-4,   8, "right", "bottom"),
            "HyenaDNA":   ( 4,  -8, "left",  "top"),
            "NTv2-50M":   (-4,  -8, "right", "top"),
            "DNABERT-2":  ( 4,   6, "left",  "bottom"),
            "GENA-LM":    ( 4,   6, "left",  "bottom"),
        }
        for _, rr in outliers.iterrows():
            dx, dy, ha, va = label_offsets.get(rr["label"], (3, 3, "left", "bottom"))
            ax_b.annotate(rr["label"], (rr["tok_share"], rr["speedup"]),
                          fontsize=5, color="0.25", ha=ha, va=va,
                          xytext=(dx, dy), textcoords="offset points")
        tied = rdf[rdf["tied"]]
        if not tied.empty:
            tx = float(tied["tok_share"].median())
            ty = float(tied["speedup"].median())
            ax_b.annotate("Evo2-1B / Evo2-7B /\nMETAGENE-1 (tied)",
                          (tx, ty), fontsize=5, color="0.25",
                          xytext=(8, 40), textcoords="offset points",
                          ha="left", va="bottom",
                          arrowprops=dict(arrowstyle="-", color="0.5",
                                          linewidth=0.4,
                                          shrinkA=0, shrinkB=2))
        ax_b.axhline(1, color="grey", lw=0.4, ls="--")
        ax_b.set_yscale("log")
        ax_b.set_xlabel("HF tokenisation share of wall-clock (%)")
        ax_b.set_ylabel("DNAtok end-to-end speedup × HF (log)")
        ax_b.set_xlim(-3, 115)
        ax_b.legend(fontsize=6, loc="upper left", frameon=False)
        ax_b.set_title("Regime classification: bottleneck $\\to$ speedup",
                       fontsize=7)
    else:
        placeholder(ax_b, "Regime classification", "RR1+RR3")

    fig.suptitle("Fig. 4 | Cross-platform reproducibility and bottleneck regime",
                 fontsize=10, y=1.04)
    out = out_dir / "Fig4_cross_platform.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


# ----------------------------------------------------------- Supplementary figures

def supp_fig_cached_lmm(figure_data: Path, out_dir: Path):
    """Supp Fig S1 — Cached LMM data panels.

    The schematic (panel a) is provided by
    `SuppFig1a_cached_lmm.tex` and composed alongside this PDF via
    subcaption in the supplementary document. This function emits
    only panels b, c, d.
    """
    fig = plt.figure(figsize=(TWO_COL, 2.4))
    gs  = fig.add_gridspec(1, 3, wspace=0.5)

    # b: warm-up curve (cache size vs warm-up)
    ax_b = fig.add_subplot(gs[0, 0])
    panel_label(ax_b, "b")
    df = load_csv(figure_data / "figure3_panel_d_warmup.csv")
    if df is not None:
        for model, sub in df.groupby("model"):
            sub = sub.sort_values("warmup_mbp")
            ax_b.plot(sub["warmup_mbp"], sub["cache_size"], marker="o",
                      label=model, linewidth=1)
        ax_b.set_xlabel("Warm-up (Mbp)")
        ax_b.set_ylabel("Cache entries")
        ax_b.set_xscale("log"); ax_b.set_yscale("log")
        ax_b.legend(fontsize=6)
        ax_b.set_title("Cache growth with warm-up", fontsize=8)
    else:
        placeholder(ax_b, "Cache size", "RR4c")

    # c: warm-up throughput
    ax_c = fig.add_subplot(gs[0, 1])
    panel_label(ax_c, "c")
    if df is not None:
        for model, sub in df.groupby("model"):
            sub = sub.sort_values("warmup_mbp")
            ax_c.plot(sub["warmup_mbp"], sub["throughput_mbp_per_s"],
                      marker="s", label=model, linewidth=1)
        ax_c.set_xlabel("Warm-up (Mbp)")
        ax_c.set_ylabel("Throughput (Mbp/s)")
        ax_c.set_xscale("log")
        ax_c.legend(fontsize=6)
        ax_c.set_title("Throughput vs warm-up", fontsize=8)
    else:
        placeholder(ax_c, "Warm-up throughput", "RR4c")

    # d: breadth-focus
    ax_d = fig.add_subplot(gs[0, 2])
    panel_label(ax_d, "d")
    df = load_csv(figure_data / "figure3_panel_e_breadth.csv")
    if df is not None:
        # Stagger label offsets by warmup_policy so labels don't pile up.
        # Policy keys must match the CSV (focused, broad, wide, minimal).
        policy_offsets = {
            "wide":    ( 8,   6, "left",  "bottom"),
            "broad":   ( 8,   8, "left",  "bottom"),
            "focused": (-8,   6, "right", "bottom"),
            "minimal": (-8,  -8, "right", "top"),
        }
        for model, sub in df.groupby("model"):
            ax_d.scatter(sub["speedup_warmup_chrom"], sub["speedup_held_out_chrom"],
                         s=40, label=model, alpha=0.8,
                         edgecolors="black", linewidth=0.4)
            # Only label one model's points to avoid duplicate annotations
            # (the warmup_policy is the same across models for any given
            # (warm-up, held-out) point).
            if model == sorted(df["model"].unique())[0]:
                for _, rr in sub.iterrows():
                    dx, dy, ha, va = policy_offsets.get(
                        rr["warmup_policy"], (3, 3, "left", "bottom"))
                    ax_d.annotate(rr["warmup_policy"],
                                  (rr["speedup_warmup_chrom"],
                                   rr["speedup_held_out_chrom"]),
                                  fontsize=5, color="0.3", ha=ha, va=va,
                                  xytext=(dx, dy), textcoords="offset points")
        m = max(df["speedup_warmup_chrom"].max(),
                df["speedup_held_out_chrom"].max(), 1.2)
        ax_d.plot([0, m], [0, m], "--", color="grey", linewidth=0.4)
        ax_d.set_xlabel("Speedup on warm-up chrom")
        ax_d.set_ylabel("Speedup on held-out chrom")
        ax_d.legend(fontsize=6, loc="lower right")
        # Use a Unicode en-dash (matplotlib doesn't expand LaTeX `--`)
        ax_d.set_title("Breadth–focus tradeoff", fontsize=7)
    else:
        placeholder(ax_d, "Breadth-focus", "RR4c")

    out = out_dir / "SuppFig1_bcd.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


def supp_fig_identity_heatmap(figure_data: Path, out_dir: Path):
    """Supp Fig S3 — bit-identity coverage heatmap.

    Heatmap of identity_rate per (model × chromosome × window) cell
    from the RR4a identity run, plus a second panel for the eight
    algorithmically generated edge cases per model. Values annotated
    inside each cell.
    """
    fig = plt.figure(figsize=(TWO_COL, 3.0))
    gs  = fig.add_gridspec(1, 2, wspace=0.55, width_ratios=[1.0, 1.15])

    # --- a: chromosome × window heatmap (4 rows = 2 models × 2 chr; 4 cols = windows)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_label(ax_a, "a")
    df = load_csv(figure_data / "figure3_panel_b_identity_matrix.csv")
    if df is not None:
        pivot = df.pivot_table(index=["model", "chromosome"],
                               columns="window_bp",
                               values="identity_rate", aggfunc="mean")
        im = ax_a.imshow(pivot.values, cmap="Greens",
                          vmin=0.99, vmax=1.0, aspect="auto")
        ax_a.set_xticks(np.arange(len(pivot.columns)))
        ax_a.set_xticklabels([f"{c}bp" for c in pivot.columns], fontsize=6)
        ax_a.set_yticks(np.arange(len(pivot.index)))
        ax_a.set_yticklabels([f"{m}\n{c}" for m, c in pivot.index],
                              fontsize=6)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax_a.text(j, i, f"{v:.2f}", ha="center", va="center",
                              fontsize=6,
                              color="white" if v >= 0.999 else "black")
        ax_a.set_title("Chromosome $\\times$ window identity", fontsize=8)
        plt.colorbar(im, ax=ax_a, fraction=0.04, shrink=0.85,
                     label="identity rate")
    else:
        placeholder(ax_a, "Chromosome × window identity heatmap", "RR4a")

    # --- b: edge-case heatmap (2 models × 8 edge cases, all 1.00 per RR4a log)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_label(ax_b, "b")
    edge_cases = ["empty_short", "all_N_1kbp", "all_A_1kbp",
                  "repeat_AT_4kbp", "repeat_GC_4kbp",
                  "GC_extreme_low", "GC_extreme_high",
                  "mixed_short_long"]
    edge_labels = ["empty short", "all-N", "all-A",
                   "repeat AT", "repeat GC",
                   "GC-low", "GC-high", "mixed length"]
    models = ["DNABERT-2", "GENA-LM"]
    edge_mat = np.ones((len(models), len(edge_cases)))
    im2 = ax_b.imshow(edge_mat, cmap="Greens", vmin=0.99, vmax=1.0,
                      aspect="auto")
    for i in range(len(models)):
        for j in range(len(edge_cases)):
            ax_b.text(j, i, "1.00", ha="center", va="center",
                      fontsize=6, color="white")
    ax_b.set_xticks(np.arange(len(edge_cases)))
    ax_b.set_xticklabels(edge_labels, rotation=45, ha="right", fontsize=6)
    ax_b.set_yticks(np.arange(len(models)))
    ax_b.set_yticklabels(models, fontsize=6)
    ax_b.set_title("Edge-case identity", fontsize=8)
    plt.colorbar(im2, ax=ax_b, fraction=0.04, shrink=0.85,
                 label="identity rate")

    fig.suptitle("Supp. Fig. S3 | Bit-identity coverage heatmap",
                 fontsize=10, y=1.05)
    out = out_dir / "SuppFig3_identity_heatmap.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


def supp_fig_ablation(figure_data: Path, out_dir: Path):
    """Supp Fig S2 — V1 dispatch falsification (H1)."""
    fig = plt.figure(figsize=(5.0, 3.4))
    ax_b = fig.add_subplot(1, 1, 1)
    df = load_csv(figure_data / "figure5_panel_b_v1_ablation.csv")
    if df is not None and "speculative_p50_ms" in df.columns:
        df["label"] = df["model"] + "\n" + df["scenario"]
        x = np.arange(len(df))
        w = 0.35
        ax_b.bar(x - w/2, df["speculative_p50_ms"], w, color=COLOR_DNATOK, label="Speculative")
        ax_b.bar(x + w/2, df["single_p50_ms"],      w, color=COLOR_HF,     label="Single")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(df["label"], rotation=45, ha="right", fontsize=6)
        ax_b.set_yscale("log")
        ax_b.set_ylabel("p50 latency (ms)")
        ax_b.set_title("Supp. Fig. S2 | Speculative $\\approx$ single dispatch",
                       fontsize=9)
        ax_b.legend(fontsize=7, frameon=False)
    else:
        placeholder(ax_b, "V1 dispatch ablation", "RR6")
    out = out_dir / "SuppFig2_ablation.pdf"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {out}")


# ----------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure-data", type=Path, required=True)
    ap.add_argument("--out-dir",     type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    apply_nm_style()

    print(f"[fig] input : {args.figure_data}")
    print(f"[fig] output: {args.out_dir}")
    # Main figures (4): overview, sustained throughput, biology, cross-platform
    fig1_overview       (args.figure_data, args.out_dir)
    fig2_sustained      (args.figure_data, args.out_dir)
    fig4_biology        (args.figure_data, args.out_dir)
    fig4_cross_platform (args.figure_data, args.out_dir)
    # Supplementary
    supp_fig_cached_lmm     (args.figure_data, args.out_dir)
    supp_fig_ablation       (args.figure_data, args.out_dir)
    supp_fig_identity_heatmap(args.figure_data, args.out_dir)
    print(f"[fig] 4 main + 3 supplementary PDFs written")


if __name__ == "__main__":
    sys.exit(main())
