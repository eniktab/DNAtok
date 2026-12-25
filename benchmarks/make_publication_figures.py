#!/usr/bin/env python3
"""Nature-Methods-style publication figures from a publication benchmark run.

Three dense main figures (each 5-6 panels) plus supplementary panels.

Usage:
    python benchmarks/make_publication_figures.py \\
        --run-dir results_hpc/publication/<timestamp> \\
        --out-dir results_hpc/figures_pub \\
        [--h200-run-dir results_hpc/publication_h200/<timestamp>]

Outputs:
    F1_main.{pdf,png}   - schematic + headline performance (6 panels)
    F2_main.{pdf,png}   - ablation deep dive (5 panels)
    F3_main.{pdf,png}   - cross-platform + real-world impact (5 panels)
    S1_*..S4_*          - supplementary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Optional

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------- Style ----------

def nature_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "axes.linewidth": 0.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 6,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
        "lines.linewidth": 0.85,
        "lines.markersize": 3.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ---------- Data ----------

def load_run(run_dir: Path) -> tuple[pd.DataFrame, dict, list[dict]]:
    df = pd.read_csv(run_dir / "bench_summary.csv")
    meta = {}
    mp = run_dir / "meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text())
    full = []
    fp = run_dir / "bench_full.json"
    if fp.exists():
        full = json.loads(fp.read_text())
    return df, meta, full


def model_family(name: str) -> str:
    if name == "__cudf_baseline__":
        return "cuDF"
    if name.startswith("NTv2"): return "NT v2"
    if name.startswith("NTv3"): return "NT v3"
    if name.startswith("HyenaDNA"): return "HyenaDNA"
    if name.startswith("Caduceus"): return "Caduceus"
    if name.startswith("DNABERT2"): return "DNABERT-2"
    if name.startswith("GENA"): return "GENA-LM"
    if name.startswith("METAGENE"): return "METAGENE-1"
    if name.startswith("Evo2"): return "Evo 2"
    return "other"


FAMILY_ORDER = ["NT v2", "NT v3", "HyenaDNA", "Caduceus", "DNABERT-2", "GENA-LM", "METAGENE-1", "Evo 2"]
METHOD_ORDER = [
    "hf_native",
    "cudf_character_tokenize",
    "cudf_ngrams_tokenize_k6",
    "dnatok_default_strict",
    "dnatok_default",
    "dnatok_pack2bit",
    "dnatok_uint8",
    "dnatok_cuda_graph",
    "dnatok_fused_triton",
]
METHOD_LABELS = {
    "hf_native":               "HF (CPU)",
    "cudf_character_tokenize": "cuDF char",
    "cudf_ngrams_tokenize_k6": "cuDF n-gram",
    "dnatok_default_strict":   "DNAtok (val.)",
    "dnatok_default":          "DNAtok",
    "dnatok_pack2bit":         "+2-bit pack",
    "dnatok_uint8":            "+uint8 IDs",
    "dnatok_cuda_graph":       "+CUDA graph",
    "dnatok_fused_triton":     "+fused Triton",
}
METHOD_COLORS = {
    "hf_native":               "#7f7f7f",
    "cudf_character_tokenize": "#c44e52",
    "cudf_ngrams_tokenize_k6": "#dd8452",
    "dnatok_default_strict":   "#94b8d3",
    "dnatok_default":          "#1f77b4",
    "dnatok_pack2bit":         "#8172b2",
    "dnatok_uint8":            "#55a868",
    "dnatok_cuda_graph":       "#937860",
    "dnatok_fused_triton":     "#d62728",
}


def speedup_vs_baseline(df: pd.DataFrame, phase: str) -> pd.DataFrame:
    sub = df[df.phase == phase]
    piv = sub.pivot_table(index="model", columns="method", values="tokens_per_sec", aggfunc="median")
    if "hf_native" not in piv.columns:
        return piv
    return piv.div(piv["hf_native"], axis=0).drop(columns=["hf_native"])


def panel_label(ax: mpl.axes.Axes, label: str, dx: float = -0.18, dy: float = 1.08) -> None:
    ax.text(dx, dy, label, transform=ax.transAxes, fontsize=10, weight="bold",
            va="top", ha="left")


# ---------- F1a schematic ----------

def draw_schematic(ax: mpl.axes.Axes) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.set_aspect("auto")
    ax.axis("off")
    cpu = "#dde8f5"; pcie = "#ffe6cc"; gpu = "#d6efd6"; opt = "#fff2a8"
    boxes = [
        (0.2, 2.0, 1.6, 1.0, "DNA strings\n(host)", cpu),
        (2.1, 2.0, 1.6, 1.0, "pinned\nASCII bytes", cpu),
        (4.0, 2.0, 1.3, 1.0, "PCIe H2D", pcie),
        (5.6, 2.0, 1.6, 1.0, "device LUT\n(256 / k-mer)", gpu),
        (7.5, 2.0, 1.6, 1.0, "embedding\ngather", gpu),
    ]
    for x, y, w, h, txt, c in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05", linewidth=0.5,
            facecolor=c, edgecolor="#555"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=6, weight="bold")
    arrow_kwargs = dict(arrowstyle="->", color="#444", linewidth=0.6, mutation_scale=8)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        y = boxes[i][1] + boxes[i][3] / 2
        ax.annotate("", xy=(x2 - 0.02, y), xytext=(x1 + 0.02, y), arrowprops=arrow_kwargs)
    # CPU/GPU region outlines
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.05, 1.85), 3.65, 1.30, boxstyle="round,pad=0.05",
        linewidth=0.4, facecolor="none", edgecolor="#999", linestyle="--"))
    ax.text(1.9, 3.25, "host", ha="center", fontsize=6, color="#666")
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.4, 1.85), 3.8, 1.30, boxstyle="round,pad=0.05",
        linewidth=0.4, facecolor="none", edgecolor="#999", linestyle="--"))
    ax.text(7.3, 3.25, "device (GPU)", ha="center", fontsize=6, color="#666")
    # Opt callouts
    opts = [
        (2.0, 0.6, "+ 2-bit pack", 2.9, 2.0),
        (4.2, 0.6, "+ uint8 IDs", 4.6, 2.0),
        (6.0, 0.6, "+ CUDA graph", 6.4, 2.0),
        (7.9, 0.6, "+ fused Triton", 8.3, 2.0),
    ]
    for ox, oy, label, tx, ty in opts:
        ax.add_patch(mpatches.FancyBboxPatch(
            (ox, oy - 0.25), 1.6, 0.5, boxstyle="round,pad=0.03",
            linewidth=0.5, facecolor=opt, edgecolor="#a08000"))
        ax.text(ox + 0.8, oy, label, ha="center", va="center",
                fontsize=5.5, weight="bold")
        ax.annotate("", xy=(tx, ty), xytext=(ox + 0.8, oy + 0.25),
                    arrowprops=dict(arrowstyle="->", color="#a08000",
                                    linewidth=0.5, linestyle="--", mutation_scale=5))


# ---------- F1 ----------

def fig1_headline(df: pd.DataFrame, out: Path) -> None:
    fig = plt.figure(figsize=(7.2, 8.4))
    gs = fig.add_gridspec(4, 6, hspace=0.55, wspace=0.55,
                          height_ratios=[1.0, 1.2, 1.2, 1.2])
    axA = fig.add_subplot(gs[0, :])                  # schematic (full row)
    axB = fig.add_subplot(gs[1, 0:3])                # encode speedup by family
    axC = fig.add_subplot(gs[1, 3:6])                # e2e speedup by family
    axD = fig.add_subplot(gs[2, 0:4])                # heatmap of speedup
    axE = fig.add_subplot(gs[2, 4:6])                # variance violin
    axF = fig.add_subplot(gs[3, 0:3])                # absolute throughput
    axG = fig.add_subplot(gs[3, 3:6])                # tokenisation share of E2E

    # ---- (a) schematic ----
    draw_schematic(axA)
    panel_label(axA, "a", dx=-0.03)

    # ---- (b) encode speedup by family ----
    sp = speedup_vs_baseline(df, "encode")
    sp = sp[~sp.index.str.startswith("__")]
    sp["family"] = sp.index.map(model_family)
    fam = sp.groupby("family").median(numeric_only=True)
    fam = fam.reindex([f for f in FAMILY_ORDER if f in fam.index])
    methods = [m for m in METHOD_ORDER if m in fam.columns and m != "hf_native"]
    fam = fam[methods]
    x = np.arange(len(fam.index))
    w = 0.85 / max(len(methods), 1)
    for i, m in enumerate(methods):
        axB.bar(x + i * w - 0.425 + w / 2, fam[m].values, width=w * 0.9,
                color=METHOD_COLORS.get(m), edgecolor="white", linewidth=0.2,
                label=METHOD_LABELS.get(m, m))
    axB.set_xticks(x)
    axB.set_xticklabels(fam.index, rotation=35, ha="right", fontsize=6)
    axB.set_ylabel(r"Encode speedup vs HF (CPU)  [$\times$]")
    axB.set_yscale("log")
    axB.axhline(1, color="black", lw=0.4, ls=":")
    panel_label(axB, "b")

    # ---- (c) e2e speedup by family ----
    sp_e = speedup_vs_baseline(df, "e2e")
    sp_e["family"] = sp_e.index.map(model_family)
    fam_e = sp_e.groupby("family").median(numeric_only=True)
    fam_e = fam_e.reindex([f for f in FAMILY_ORDER if f in fam_e.index])
    methods_e = [m for m in METHOD_ORDER if m in fam_e.columns and m != "hf_native"]
    fam_e = fam_e[methods_e]
    x = np.arange(len(fam_e.index))
    w = 0.85 / max(len(methods_e), 1)
    for i, m in enumerate(methods_e):
        axC.bar(x + i * w - 0.425 + w / 2, fam_e[m].values, width=w * 0.9,
                color=METHOD_COLORS.get(m), edgecolor="white", linewidth=0.2)
    axC.set_xticks(x)
    axC.set_xticklabels(fam_e.index, rotation=35, ha="right", fontsize=6)
    axC.set_yscale("log")
    axC.set_ylabel(r"E2E speedup vs HF (CPU)  [$\times$]")
    axC.axhline(1, color="black", lw=0.4, ls=":")
    panel_label(axC, "c")

    # ---- (d) speedup heatmap ----
    models = sorted([m for m in df["model"].unique() if not m.startswith("__")],
                    key=lambda m: (FAMILY_ORDER.index(model_family(m)) if model_family(m) in FAMILY_ORDER else 99, m))
    methods_all = [m for m in METHOD_ORDER if m != "hf_native" and m in df["method"].unique()]
    mat = np.full((len(models), len(methods_all)), np.nan)
    for i, mdl in enumerate(models):
        base_row = df[(df.model == mdl) & (df.method == "hf_native") & (df.phase == "encode")]
        if base_row.empty:
            continue
        base = base_row["tokens_per_sec"].median()
        for j, m in enumerate(methods_all):
            row = df[(df.model == mdl) & (df.method == m) & (df.phase == "encode")]
            if row.empty:
                continue
            mat[i, j] = row["tokens_per_sec"].median() / base
    im = axD.imshow(mat, cmap="viridis", aspect="auto",
                     norm=mpl.colors.LogNorm(vmin=max(np.nanmin(mat[mat > 0]), 0.5), vmax=np.nanmax(mat) * 1.05))
    axD.set_xticks(np.arange(len(methods_all)))
    axD.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods_all],
                         rotation=45, ha="right", fontsize=5.5)
    axD.set_yticks(np.arange(len(models)))
    axD.set_yticklabels(models, fontsize=5)
    cbar = fig.colorbar(im, ax=axD, fraction=0.03, pad=0.02)
    cbar.set_label(r"speedup [$\times$, log]", fontsize=6)
    cbar.ax.tick_params(labelsize=5)
    panel_label(axD, "d")

    # ---- (e) variance violin ----
    var_methods = ["hf_native", "dnatok_default", "dnatok_uint8",
                   "dnatok_pack2bit", "dnatok_cuda_graph"]
    var_methods = [m for m in var_methods if m in df["method"].unique()]
    enc = df[(df.phase == "encode") & (~df.model.str.startswith("__"))]
    sb = [enc[enc.method == m]["tokens_per_sec"].values for m in var_methods]
    # Convert to M tok/s
    sb = [s / 1e6 for s in sb]
    parts = axE.violinplot(sb, positions=np.arange(len(var_methods)),
                            widths=0.7, showmedians=True, showextrema=False)
    for pc, m in zip(parts['bodies'], var_methods):
        pc.set_facecolor(METHOD_COLORS.get(m, "#888"))
        pc.set_alpha(0.6)
        pc.set_edgecolor("#444")
        pc.set_linewidth(0.4)
    if "cmedians" in parts:
        parts["cmedians"].set_color("#222")
        parts["cmedians"].set_linewidth(0.6)
    axE.set_xticks(np.arange(len(var_methods)))
    axE.set_xticklabels([METHOD_LABELS.get(m, m) for m in var_methods],
                         rotation=35, ha="right", fontsize=6)
    axE.set_yscale("log")
    axE.set_ylabel("Throughput (M tok/s)")
    panel_label(axE, "e")

    # ---- (f) absolute throughput rank ----
    method_med = enc.groupby("method")["tokens_per_sec"].median().sort_values()
    method_med = method_med.reindex([m for m in METHOD_ORDER if m in method_med.index])
    cudf_med = df[df.method.isin(["cudf_character_tokenize", "cudf_ngrams_tokenize_k6"])
                  ].groupby("method")["tokens_per_sec"].median()
    for m, v in cudf_med.items():
        method_med[m] = v
    method_med = method_med.dropna().sort_values()
    bars = axF.barh([METHOD_LABELS.get(m, m) for m in method_med.index],
                     method_med.values / 1e6,
                     color=[METHOD_COLORS.get(m, "#999") for m in method_med.index],
                     edgecolor="white", linewidth=0.2)
    axF.set_xscale("log")
    axF.set_xlabel("Tokens / sec  [M, log]")
    for i, (m, v) in enumerate(method_med.items()):
        axF.text(v / 1e6 * 1.3, i, f"{v/1e6:.0f}", va="center", fontsize=5)
    panel_label(axF, "f")

    # ---- (g) tokenisation share of E2E ----
    enc_t = df[df.phase == "encode"].groupby(["model", "method"])["p50_ms"].median().reset_index()
    e2e_t = df[df.phase == "e2e"].groupby(["model", "method"])["p50_ms"].median().reset_index()
    merged = e2e_t.merge(enc_t, on=["model", "method"], suffixes=("_e2e", "_enc"))
    merged["tok_frac"] = merged["p50_ms_enc"] / merged["p50_ms_e2e"]
    merged["fam"] = merged["model"].map(model_family)
    keep_methods = ["hf_native", "dnatok_default", "dnatok_cuda_graph"]
    keep = merged[merged.method.isin(keep_methods)]
    fam_frac = keep.pivot_table(index="fam", columns="method", values="tok_frac", aggfunc="median")
    fam_frac = fam_frac.reindex([f for f in FAMILY_ORDER if f in fam_frac.index])
    x = np.arange(len(fam_frac.index))
    methods_g = [m for m in keep_methods if m in fam_frac.columns]
    w = 0.85 / max(len(methods_g), 1)
    for i, m in enumerate(methods_g):
        axG.bar(x + i * w - 0.425 + w / 2, fam_frac[m].values * 100, width=w * 0.9,
                color=METHOD_COLORS.get(m), edgecolor="white", linewidth=0.2,
                label=METHOD_LABELS.get(m, m))
    axG.set_xticks(x)
    axG.set_xticklabels(fam_frac.index, rotation=35, ha="right", fontsize=6)
    axG.set_ylabel("Tokenisation / E2E latency  [%]")
    axG.set_ylim(0, 100)
    axG.axhline(50, color="black", lw=0.4, ls=":")
    axG.legend(fontsize=5)
    panel_label(axG, "g")

    # Legend at bottom (b/c)
    handles, labels = axB.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=min(len(labels), 7),
               loc="upper center", bbox_to_anchor=(0.5, 0.69), fontsize=6)

    fig.savefig(out / "F1_main.pdf")
    fig.savefig(out / "F1_main.png", dpi=300)
    plt.close(fig)


# ---------- F2 ----------

def fig2_ablation(df: pd.DataFrame, full: list[dict], out: Path) -> None:
    fig = plt.figure(figsize=(7.2, 7.0))
    gs = fig.add_gridspec(3, 6, hspace=0.55, wspace=0.55)
    axA = fig.add_subplot(gs[0, 0:2])   # contribution per scenario for HyenaDNA
    axB = fig.add_subplot(gs[0, 2:4])   # contribution per scenario for NTv3
    axC = fig.add_subplot(gs[0, 4:6])   # contribution per scenario for Caduceus
    axD = fig.add_subplot(gs[1, 0:3])   # H2D bandwidth bar (achieved GB/s vs payload size)
    axE = fig.add_subplot(gs[1, 3:6])   # latency CDF (B=1, T=128)
    axF = fig.add_subplot(gs[2, 0:3])   # energy per iter (J)
    axG = fig.add_subplot(gs[2, 3:6])   # peak memory per method

    panels_models = ["HyenaDNA_small_32k", "NTv3_100M_post", "Caduceus_ph_131k_16L"]
    axes_ablation = [axA, axB, axC]
    sc_order = ["short", "standard", "long", "large_batch", "ultra_long"]
    abl_methods = ["dnatok_default_strict", "dnatok_default", "dnatok_pack2bit",
                   "dnatok_uint8", "dnatok_cuda_graph"]
    for ax, mdl, letter in zip(axes_ablation, panels_models, "abc"):
        sub = df[(df.model == mdl) & (df.phase == "encode")]
        if sub.empty:
            ax.set_visible(False); continue
        piv = sub.pivot_table(index="scenario", columns="method",
                              values="tokens_per_sec", aggfunc="median")
        if "hf_native" not in piv.columns:
            continue
        sp = piv.div(piv["hf_native"], axis=0)
        sp = sp.reindex(sc_order).dropna(how="all")
        present = [m for m in abl_methods if m in sp.columns]
        sp = sp[present]
        x = np.arange(len(sp.index))
        w = 0.85 / max(len(present), 1)
        for i, m in enumerate(present):
            ax.bar(x + i * w - 0.425 + w / 2, sp[m].values, width=w * 0.9,
                   color=METHOD_COLORS.get(m), edgecolor="white", linewidth=0.2,
                   label=METHOD_LABELS.get(m, m))
        ax.axhline(1, color="black", lw=0.4, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(sp.index, rotation=35, ha="right", fontsize=6)
        ax.set_yscale("log")
        if ax is axA:
            ax.set_ylabel(r"Speedup vs HF  [$\times$]")
        ax.set_title(mdl.replace("_", " "), fontsize=6.5)
        panel_label(ax, letter)

    # ---- (d) H2D bandwidth across payload sizes ----
    h2d = df[df.phase == "h2d"].copy()
    if not h2d.empty:
        h2d_methods = ["hf_native_h2d_only", "dnatok_h2d_only", "dnatok_pack2bit_h2d_only"]
        h2d_labels = {"hf_native_h2d_only": "HF int64 ids",
                      "dnatok_h2d_only": "DNAtok uint8 bytes",
                      "dnatok_pack2bit_h2d_only": "DNAtok 2-bit pack"}
        h2d_colors = {"hf_native_h2d_only": METHOD_COLORS["hf_native"],
                      "dnatok_h2d_only": METHOD_COLORS["dnatok_default"],
                      "dnatok_pack2bit_h2d_only": METHOD_COLORS["dnatok_pack2bit"]}
        for m in h2d_methods:
            sub = h2d[h2d.method == m].sort_values("bytes_h2d")
            if sub.empty:
                continue
            grp = sub.groupby("bytes_h2d")["h2d_gbps"].median().reset_index()
            axD.plot(grp["bytes_h2d"] / 1024, grp["h2d_gbps"],
                     marker="o", color=h2d_colors.get(m),
                     label=h2d_labels.get(m, m))
        axD.set_xscale("log")
        axD.set_xlabel("Payload size  [KB]")
        axD.set_ylabel("Achieved H2D bandwidth (GB/s)")
        axD.legend(fontsize=5)
        # Theoretical PCIe Gen4 x16 ≈ 32 GB/s
        axD.axhline(32, color="#888", lw=0.4, ls="--")
        axD.text(axD.get_xlim()[1] * 0.6, 32 * 1.05,
                 "PCIe Gen4 x16 ceiling", fontsize=5, color="#666")
    panel_label(axD, "d")

    # ---- (e) Latency CDF (B=1, T=128) ----
    cdf_methods = ["hf_native", "dnatok_default", "dnatok_cuda_graph"]
    plotted_any = False
    for rec in full:
        if rec.get("phase") != "latency_cdf":
            continue
        m = rec["method"]
        if m not in cdf_methods:
            continue
        durs = sorted(rec.get("durations_ms", []))
        if not durs:
            continue
        durs = np.array(durs)
        # Aggregate across models: average each rank? Just plot one CDF
        # per (method, model) but with thin lines, then a bold mean line
        cdf = np.arange(1, len(durs) + 1) / len(durs)
        axE.plot(durs * 1000, cdf, color=METHOD_COLORS.get(m, "#888"),
                  alpha=0.3, linewidth=0.3)
        plotted_any = True
    # Mean CDF across models per method
    by_method = {}
    for rec in full:
        if rec.get("phase") != "latency_cdf":
            continue
        m = rec["method"]
        if m not in cdf_methods:
            continue
        by_method.setdefault(m, []).extend(rec.get("durations_ms", []))
    for m, durs in by_method.items():
        if not durs:
            continue
        durs = np.array(sorted(durs))
        cdf = np.arange(1, len(durs) + 1) / len(durs)
        axE.plot(durs * 1000, cdf, color=METHOD_COLORS.get(m, "#888"),
                  linewidth=1.0, label=METHOD_LABELS.get(m, m))
    axE.set_xscale("log")
    axE.set_xlabel(r"Per-iter latency  [$\mu$s]")
    axE.set_ylabel("CDF")
    axE.set_title("B=1, T=128 inference latency", fontsize=6.5)
    if plotted_any:
        axE.legend(fontsize=5)
    panel_label(axE, "e")

    # ---- (f) Energy per iteration ----
    if "energy_j" in df.columns and (df.energy_j > 0).any():
        enc = df[(df.phase == "encode") & (df.energy_j > 0)]
        e_med = enc.groupby("method")["energy_j"].median().sort_values()
        e_med = e_med.reindex([m for m in METHOD_ORDER if m in e_med.index])
        bars = axF.barh([METHOD_LABELS.get(m, m) for m in e_med.index],
                         e_med.values * 1000,  # mJ
                         color=[METHOD_COLORS.get(m, "#888") for m in e_med.index],
                         edgecolor="white", linewidth=0.2)
        axF.set_xscale("log")
        axF.set_xlabel("Energy / iteration  [mJ, log]")
    panel_label(axF, "f")

    # ---- (g) Peak memory per method ----
    if "peak_memory_mb" in df.columns and (df.peak_memory_mb > 0).any():
        enc = df[(df.phase == "encode") & (df.peak_memory_mb > 0)]
        mem_med = enc.groupby("method")["peak_memory_mb"].median().sort_values()
        mem_med = mem_med.reindex([m for m in METHOD_ORDER if m in mem_med.index])
        axG.barh([METHOD_LABELS.get(m, m) for m in mem_med.index],
                  mem_med.values,
                  color=[METHOD_COLORS.get(m, "#888") for m in mem_med.index],
                  edgecolor="white", linewidth=0.2)
        axG.set_xlabel("Peak VRAM delta  [MB]")
    panel_label(axG, "g")

    fig.savefig(out / "F2_main.pdf")
    fig.savefig(out / "F2_main.png", dpi=300)
    plt.close(fig)


# ---------- F3 ----------

def fig3_cross_platform(df: pd.DataFrame,
                         h200_df: Optional[pd.DataFrame],
                         a100_df: Optional[pd.DataFrame],
                         out: Path) -> None:
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 6, hspace=0.55, wspace=0.55)
    axA = fig.add_subplot(gs[0, 0:3])   # GB10 vs H200 vs A100 throughput per method
    axB = fig.add_subplot(gs[0, 3:6])   # Pareto frontier latency vs throughput
    axC = fig.add_subplot(gs[1, 0:3])   # Scaling with sequence length
    axD = fig.add_subplot(gs[1, 3:6])   # Wall time per Gbp / cost extrapolation

    # ---- (a) GB10 vs H200 vs A100 ----
    methods_a = ["hf_native", "dnatok_default", "dnatok_uint8",
                  "dnatok_pack2bit", "dnatok_cuda_graph"]

    def med_by_method(_df):
        return _df[_df.phase == "encode"].groupby("method")["tokens_per_sec"].median()

    rows = []
    rows.append(("GB10 (Blackwell, sm_121)", "#3a7", med_by_method(df)))
    if h200_df is not None:
        rows.append(("H200 (Hopper, sm_90)", "#76b", med_by_method(h200_df)))
    if a100_df is not None:
        rows.append(("A100 (Ampere, sm_80)", "#d97", med_by_method(a100_df)))

    x = np.arange(len(methods_a))
    bar_w = 0.8 / max(len(rows), 1)
    for i, (label, color, ser) in enumerate(rows):
        ser = ser.reindex([m for m in methods_a if m in ser.index])
        vals = ser.values / 1e6
        offset = i * bar_w - 0.4 + bar_w / 2
        axA.bar(x + offset, vals, bar_w * 0.9,
                color=color, edgecolor="white", linewidth=0.2, label=label)
    axA.set_xticks(x)
    axA.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods_a],
                        rotation=35, ha="right", fontsize=6)
    axA.set_yscale("log")
    axA.set_ylabel("Tokens / sec  [M, log]")
    title = "Cross-platform throughput"
    if h200_df is None or a100_df is None:
        missing = []
        if h200_df is None: missing.append("H200")
        if a100_df is None: missing.append("A100")
        title += f" ({' & '.join(missing)} pending)"
    axA.set_title(title, fontsize=6.5)
    axA.legend(fontsize=5)
    panel_label(axA, "a")

    # ---- (b) Pareto: latency vs throughput ----
    enc = df[(df.phase == "encode") & (~df.model.str.startswith("__"))]
    grp = enc.groupby("method").agg(p50=("p50_ms", "median"),
                                    tps=("tokens_per_sec", "median"))
    for m in grp.index:
        axB.scatter(grp.loc[m, "p50"], grp.loc[m, "tps"] / 1e6,
                    s=30, color=METHOD_COLORS.get(m, "#888"),
                    edgecolor="black", linewidth=0.3,
                    label=METHOD_LABELS.get(m, m))
    axB.set_xscale("log"); axB.set_yscale("log")
    axB.set_xlabel(r"Median latency  [ms]")
    axB.set_ylabel(r"Throughput  [M tok/s]")
    axB.legend(fontsize=5, loc="lower left")
    panel_label(axB, "b")

    # ---- (c) Scaling with sequence length ----
    scaling_methods = ["hf_native", "dnatok_default", "dnatok_uint8",
                       "dnatok_pack2bit", "dnatok_cuda_graph"]
    enc_scale = enc[enc.method.isin(scaling_methods)]
    by_len = enc_scale.groupby(["seq_len", "method"])["tokens_per_sec"].median().reset_index()
    for m in scaling_methods:
        rows = by_len[by_len.method == m].sort_values("seq_len")
        if rows.empty: continue
        axC.plot(rows["seq_len"], rows["tokens_per_sec"] / 1e6,
                 marker="o", color=METHOD_COLORS.get(m),
                 label=METHOD_LABELS.get(m, m))
    axC.set_xscale("log"); axC.set_yscale("log")
    axC.set_xlabel("Sequence length (tokens)")
    axC.set_ylabel("Throughput (M tok/s)")
    axC.legend(fontsize=5)
    panel_label(axC, "c")

    # ---- (d) Wall time per Gbp at human-genome scale ----
    # Human haploid genome ≈ 3.1 Gbp. Compute wall-clock seconds.
    GENOME_BP = 3.1e9
    methods_d = ["hf_native", "dnatok_default", "dnatok_cuda_graph"]
    bars = []
    labels = []
    for m in methods_d:
        sub = enc[enc.method == m]
        if sub.empty: continue
        tps_med = sub["tokens_per_sec"].median()
        secs = GENOME_BP / tps_med
        bars.append(secs)
        labels.append(METHOD_LABELS.get(m, m))
    axD.barh(labels, bars, color=[METHOD_COLORS.get(m) for m in methods_d],
             edgecolor="white", linewidth=0.2)
    axD.set_xscale("log")
    axD.set_xlabel("Wall-time per haploid genome (3.1 Gbp)  [s, log]")
    for i, v in enumerate(bars):
        if v < 1:
            t = f"{v*1000:.0f} ms"
        elif v < 60:
            t = f"{v:.1f} s"
        else:
            t = f"{v/60:.1f} min"
        axD.text(v * 1.5, i, t, va="center", fontsize=5)
    panel_label(axD, "d")

    fig.savefig(out / "F3_main.pdf")
    fig.savefig(out / "F3_main.png", dpi=300)
    plt.close(fig)


# ---------- Supplementary ----------

def supp_per_scenario(df: pd.DataFrame, out: Path) -> None:
    scenarios = ["short", "standard", "long", "large_batch", "ultra_long"]
    scenarios = [s for s in scenarios if s in df["scenario"].unique()]
    if not scenarios:
        return
    fig, axes = plt.subplots(1, len(scenarios), figsize=(2.4 * len(scenarios), 3.5),
                              sharey=True)
    if len(scenarios) == 1:
        axes = [axes]
    for ax, sc in zip(axes, scenarios):
        sub = df[(df.scenario == sc) & (df.phase == "encode") &
                 (~df.model.str.startswith("__"))]
        if sub.empty: continue
        piv = sub.pivot_table(index="model", columns="method",
                              values="tokens_per_sec", aggfunc="median") / 1e6
        methods = [m for m in METHOD_ORDER if m in piv.columns]
        piv = piv[methods].sort_index()
        piv.plot(kind="bar", ax=ax, width=0.8,
                 color=[METHOD_COLORS.get(m) for m in piv.columns],
                 edgecolor="white", linewidth=0.2)
        ax.set_yscale("log")
        ax.set_title(sc, fontsize=7, weight="bold")
        ax.set_xlabel("")
        if ax is axes[0]:
            ax.set_ylabel("M tok / s")
        ax.legend([], frameon=False)
        ax.tick_params(axis="x", rotation=70, labelsize=5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=min(len(labels), 7),
               loc="lower center", bbox_to_anchor=(0.5, -0.05), fontsize=6)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out / "S1_per_scenario.pdf")
    fig.savefig(out / "S1_per_scenario.png", dpi=200)
    plt.close(fig)


# ---------- Main ----------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--h200-run-dir", type=Path, default=None,
                        help="Optional H200 run directory for cross-platform panel")
    parser.add_argument("--a100-run-dir", type=Path, default=None,
                        help="Optional A100 run directory for cross-platform panel")
    parser.add_argument("--out-dir", type=Path, default=Path("results_hpc/figures_pub"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df, meta, full = load_run(args.run_dir)
    print(f"Loaded {len(df)} trials from {args.run_dir}")
    print(f"Models: {df['model'].nunique()}  methods: {df['method'].nunique()}  scenarios: {df['scenario'].nunique()}")

    h200_df = None
    if args.h200_run_dir is not None:
        h200_df, _, _ = load_run(args.h200_run_dir)
        print(f"Loaded {len(h200_df)} H200 trials from {args.h200_run_dir}")
    a100_df = None
    if args.a100_run_dir is not None:
        a100_df, _, _ = load_run(args.a100_run_dir)
        print(f"Loaded {len(a100_df)} A100 trials from {args.a100_run_dir}")

    nature_style()
    fig1_headline(df, args.out_dir)
    fig2_ablation(df, full, args.out_dir)
    fig3_cross_platform(df, h200_df, a100_df, args.out_dir)
    supp_per_scenario(df, args.out_dir)
    print(f"Wrote figures to {args.out_dir}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
