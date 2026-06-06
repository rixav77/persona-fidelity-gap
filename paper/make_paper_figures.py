"""Generate publication-quality figures from fidelity_metrics.json files.

Produces PDFs (vector) and PNGs (300 DPI) for the paper:
  fig_fgi_grid
  fig_coverage_homogeneity
  fig_local_vs_global
  fig_umap_combined            (copied from results)
  fig_paired_distance_violin
  fig_norm_ratio

Usage:
    python make_paper_figures.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------- paths ----------
ROOT = Path("/home/shivank_g/projects/human-persona-alignment")
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["Musical_Instruments", "Software", "Video_Games", "Combined"]
SPLIT_LABELS = {
    "Musical_Instruments": "Music. Instr.",
    "Software": "Software",
    "Video_Games": "Video Games",
    "Combined": "Combined",
}
MODELS = ["Llama-3.1-8B-Instruct", "Qwen3-4B-Instruct-2507"]
MODEL_SHORT = {
    "Llama-3.1-8B-Instruct": "Llama",
    "Qwen3-4B-Instruct-2507": "Qwen",
}

# ---------- matplotlib style ----------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.titlesize": 10,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------- data loading ----------
def load_fidelity(split: str, model: str) -> dict:
    p = RESULTS_DIR / split / model / "fidelity_metrics.json"
    with open(p) as f:
        return json.load(f)


def load_grounded(split: str, model: str) -> dict:
    p = RESULTS_DIR / split / model / "grounded_fidelity_metrics.json"
    with open(p) as f:
        return json.load(f)


def metric_row(fid: dict, label: str) -> dict | None:
    for row in fid.get("metrics", []):
        if row["label"] == label:
            return row
    return None


def fgi_row(fid: dict, label: str) -> dict | None:
    for row in fid.get("fgi", []):
        if row["label"] == label:
            return row
    return None


# Cache loads across all splits/models.
FID = {}
GRO = {}
for split in SPLITS:
    FID[split] = {}
    GRO[split] = {}
    for model in MODELS:
        FID[split][model] = load_fidelity(split, model)
        GRO[split][model] = load_grounded(split, model)


# ---------- color palette (matplotlib only, colorblind-friendly) ----------
SOURCE_COLORS = {
    "real_subsample":      "#444444",   # dark grey
    "synthetic_dirichlet": "#1f77b4",   # blue
    "synthetic_gmm":       "#2ca02c",   # green
    "synthetic_prototype": "#9467bd",   # purple
    "llm_grounded_Llama":  "#d62728",   # red
    "llm_grounded_Qwen":   "#ff7f0e",   # orange
    "random_baseline":     "#7f7f7f",   # mid grey
}

SOURCE_LABEL = {
    "real_subsample":      "Real (subsample)",
    "synthetic_dirichlet": "Synth. Dirichlet",
    "synthetic_gmm":       "Synth. GMM",
    "synthetic_prototype": "Synth. Prototype",
    "llm_grounded_Llama":  "LLM grounded (Llama)",
    "llm_grounded_Qwen":   "LLM grounded (Qwen)",
    "random_baseline":     "Random baseline",
}

# Per-split color for scatter
SPLIT_COLORS = {
    "Musical_Instruments": "#1f77b4",
    "Software":            "#2ca02c",
    "Video_Games":         "#d62728",
    "Combined":            "#9467bd",
}


# ============================================================
# Figure 1: FGI grid
# ============================================================
def fig_fgi_grid():
    metrics_keys = ["fgi_fpd", "fgi_mmd", "fgi_swd", "fgi_coverage"]
    metric_titles = ["FGI-FPD", "FGI-MMD", "FGI-SWD", "FGI-Coverage"]
    sources = [
        "synthetic_dirichlet",
        "synthetic_gmm",
        "synthetic_prototype",
        "llm_grounded_Llama",
        "llm_grounded_Qwen",
        "random_baseline",
    ]

    n_groups = len(SPLITS)
    n_bars = len(sources)
    bar_w = 0.8 / n_bars
    x_idx = np.arange(n_groups)
    cap = 5.0  # clip for visualization

    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.4), sharey=False)

    for ax, key, title in zip(axes, metrics_keys, metric_titles):
        for j, src in enumerate(sources):
            vals = []
            clipped = []
            for split in SPLITS:
                if src.startswith("llm_grounded"):
                    model = "Llama-3.1-8B-Instruct" if "Llama" in src else "Qwen3-4B-Instruct-2507"
                    row = fgi_row(FID[split][model], "llm_grounded")
                else:
                    # identical across models -> read Llama copy
                    row = fgi_row(FID[split]["Llama-3.1-8B-Instruct"], src)
                v = row[key] if row else 0.0
                clipped_flag = v > cap
                v = min(v, cap)
                vals.append(v)
                clipped.append(clipped_flag)

            offsets = x_idx + (j - n_bars / 2 + 0.5) * bar_w
            ax.bar(
                offsets, vals, bar_w * 0.95,
                color=SOURCE_COLORS[src], edgecolor="black", linewidth=0.3,
                label=SOURCE_LABEL[src],
            )
            for xi, vi, c in zip(offsets, vals, clipped):
                if c:
                    ax.text(xi, vi, "*", ha="center", va="bottom", fontsize=6, color="black")

        ax.axhline(0.0, color="black", lw=0.5, ls="-")
        ax.axhline(1.0, color="grey", lw=0.5, ls="--")
        ax.set_xticks(x_idx)
        ax.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], rotation=25, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(top=cap * 1.05)
        ax.tick_params(axis="y", labelsize=7)
        # Light dotted y-grid
        ax.yaxis.grid(True, ls=":", lw=0.4, color="grey", alpha=0.5)
        ax.set_axisbelow(True)
        # Spines
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    axes[0].set_ylabel("FGI (0=real, 1=random; * clipped)", fontsize=8)

    handles = [
        mpatches.Patch(color=SOURCE_COLORS[s], label=SOURCE_LABEL[s])
        for s in sources
    ]
    fig.legend(
        handles=handles,
        loc="lower center", ncol=6, frameon=False,
        bbox_to_anchor=(0.5, -0.05), fontsize=7,
        handlelength=1.5, columnspacing=1.2, handletextpad=0.4,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT_DIR / "fig_fgi_grid.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig_fgi_grid.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ============================================================
# Figure 2: Coverage + Homogeneity
# ============================================================
def fig_coverage_homogeneity():
    sources = [
        "real_subsample",
        "synthetic_dirichlet",
        "synthetic_gmm",
        "synthetic_prototype",
        "llm_grounded_Llama",
        "llm_grounded_Qwen",
    ]

    n_groups = len(SPLITS)
    n_bars = len(sources)
    bar_w = 0.85 / n_bars
    x_idx = np.arange(n_groups)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(6.9, 2.4))

    # ----- Left: Coverage -----
    for j, src in enumerate(sources):
        vals = []
        for split in SPLITS:
            if src.startswith("llm_grounded"):
                model = "Llama-3.1-8B-Instruct" if "Llama" in src else "Qwen3-4B-Instruct-2507"
                row = metric_row(FID[split][model], "llm_grounded")
            else:
                row = metric_row(FID[split]["Llama-3.1-8B-Instruct"], src)
            vals.append(row["coverage"] if row else 0.0)
        offsets = x_idx + (j - n_bars / 2 + 0.5) * bar_w
        axL.bar(offsets, vals, bar_w * 0.95,
                color=SOURCE_COLORS[src], edgecolor="black", linewidth=0.3,
                label=SOURCE_LABEL[src])

    axL.set_xticks(x_idx)
    axL.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], rotation=20, ha="right", fontsize=7)
    axL.set_ylabel("PRDC Coverage", fontsize=8)
    axL.set_title("Coverage of real manifold", fontsize=9)
    axL.set_ylim(0, 1.05)
    axL.yaxis.grid(True, ls=":", lw=0.4, color="grey", alpha=0.5)
    axL.set_axisbelow(True)
    for sp in ("top", "right"):
        axL.spines[sp].set_visible(False)

    # ----- Right: intra-group cosine (mean +/- std) -----
    for j, src in enumerate(sources):
        means = []
        stds = []
        for split in SPLITS:
            if src.startswith("llm_grounded"):
                model = "Llama-3.1-8B-Instruct" if "Llama" in src else "Qwen3-4B-Instruct-2507"
                row = metric_row(FID[split][model], "llm_grounded")
            else:
                row = metric_row(FID[split]["Llama-3.1-8B-Instruct"], src)
            if row:
                means.append(row["cosine_mean"])
                stds.append(row["cosine_std"])
            else:
                means.append(0.0)
                stds.append(0.0)
        offsets = x_idx + (j - n_bars / 2 + 0.5) * bar_w
        axR.bar(offsets, means, bar_w * 0.95,
                yerr=stds, ecolor="black", error_kw={"lw": 0.5, "capsize": 1.2},
                color=SOURCE_COLORS[src], edgecolor="black", linewidth=0.3,
                label=SOURCE_LABEL[src])

    # horizontal line per split for real_paired intra-cosine
    real_paired_means = []
    for split in SPLITS:
        # this is in grounded_fidelity_metrics.json; identical across models
        rpm = GRO[split]["Llama-3.1-8B-Instruct"]["cosine_intra_real_paired"]["mean"]
        real_paired_means.append(rpm)
    # Draw small horizontal segments centered on each group
    half_span = (n_bars * bar_w) / 2 * 0.95
    for xi, rpm in zip(x_idx, real_paired_means):
        axR.hlines(rpm, xi - half_span, xi + half_span,
                   colors=SOURCE_COLORS["real_subsample"], linestyles=":", lw=1.0,
                   label="_nolegend_")

    axR.set_xticks(x_idx)
    axR.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], rotation=20, ha="right", fontsize=7)
    axR.set_ylabel("Mean intra-group cosine", fontsize=8)
    axR.set_title("Intra-group similarity (mean +/- std)", fontsize=9)
    axR.set_ylim(-0.2, 1.2)
    axR.yaxis.grid(True, ls=":", lw=0.4, color="grey", alpha=0.5)
    axR.set_axisbelow(True)
    for sp in ("top", "right"):
        axR.spines[sp].set_visible(False)

    handles = [mpatches.Patch(color=SOURCE_COLORS[s], label=SOURCE_LABEL[s]) for s in sources]
    handles.append(plt.Line2D([0], [0], color=SOURCE_COLORS["real_subsample"], ls=":",
                              lw=1.0, label="Real paired (intra)"))
    fig.legend(
        handles=handles,
        loc="lower center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, -0.10), fontsize=7,
        handlelength=1.5, columnspacing=1.2, handletextpad=0.4,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(OUT_DIR / "fig_coverage_homogeneity.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig_coverage_homogeneity.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ============================================================
# Figure 3: local vs global scatter
# ============================================================
def fig_local_vs_global():
    fig, ax = plt.subplots(1, 1, figsize=(3.3, 3.0))

    # Real-subsample coverage band per split (horizontal bands)
    real_covs = []
    for split in SPLITS:
        row = metric_row(FID[split]["Llama-3.1-8B-Instruct"], "real_subsample")
        real_covs.append(row["coverage"])
    if real_covs:
        ax.axhspan(min(real_covs) - 0.005, max(real_covs) + 0.005,
                   color="lightgrey", alpha=0.45, lw=0,
                   label="Real-subsample coverage band")

    # chance line
    ax.axvline(0.5, color="black", lw=0.6, ls="--", label="Chance (rank acc=0.5)")

    markers = {"Llama-3.1-8B-Instruct": "o", "Qwen3-4B-Instruct-2507": "s"}

    # plot 8 points
    for split in SPLITS:
        for model in MODELS:
            x = GRO[split][model]["paired_rank_accuracy"]["accuracy"]
            row = metric_row(FID[split][model], "llm_grounded")
            y = row["coverage"]
            ax.scatter(x, y,
                       marker=markers[model],
                       s=42,
                       color=SPLIT_COLORS[split],
                       edgecolor="black", linewidth=0.5, zorder=3)

    ax.set_xlabel("Paired rank accuracy (item-level)", fontsize=8)
    ax.set_ylabel("PRDC Coverage of LLM grounded", fontsize=8)
    ax.set_title("Local-global tradeoff:\nhigh item-level rank accuracy vs low population coverage",
                 fontsize=8.5)

    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(-0.02, max(0.2, max(real_covs) + 0.05))
    ax.yaxis.grid(True, ls=":", lw=0.4, color="grey", alpha=0.5)
    ax.xaxis.grid(True, ls=":", lw=0.4, color="grey", alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # Legends: split (color) + model (marker)
    split_handles = [mpatches.Patch(color=SPLIT_COLORS[s], label=SPLIT_LABELS[s]) for s in SPLITS]
    model_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="grey",
                   markeredgecolor="black", markersize=6, label="Llama"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="grey",
                   markeredgecolor="black", markersize=6, label="Qwen"),
    ]
    leg1 = ax.legend(handles=split_handles, loc="upper left", fontsize=6.5,
                     frameon=False, title="Split",
                     title_fontsize=7, handlelength=1.0)
    ax.add_artist(leg1)
    ax.legend(handles=model_handles, loc="lower right", fontsize=6.5,
              frameon=False, title="Model", title_fontsize=7,
              handlelength=1.0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_local_vs_global.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig_local_vs_global.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ============================================================
# Figure 4: copy UMAP
# ============================================================
def fig_umap_combined():
    src = (RESULTS_DIR / "Combined" / "Llama-3.1-8B-Instruct" /
           "figures" / "umap_scatter.png")
    dst = OUT_DIR / "fig_umap_combined.png"
    if src.exists():
        shutil.copyfile(src, dst)
    else:
        print(f"WARNING: UMAP source missing: {src}")


# ============================================================
# Figure 5: paired distance bar (mean +/- std) with pct_close_0.3 overlay
# ============================================================
def fig_paired_distance_violin():
    fig, ax = plt.subplots(1, 1, figsize=(6.9, 2.6))

    n_groups = len(SPLITS)
    n_bars = 2
    bar_w = 0.36
    x_idx = np.arange(n_groups)

    model_color = {
        "Llama-3.1-8B-Instruct": "#d62728",
        "Qwen3-4B-Instruct-2507": "#ff7f0e",
    }

    for j, model in enumerate(MODELS):
        means = []
        stds = []
        pcts = []
        for split in SPLITS:
            d = GRO[split][model]["paired_cosine_distance"]
            means.append(d["mean"])
            stds.append(d["std"])
            pcts.append(d["pct_close_0.3"])
        offsets = x_idx + (j - 0.5) * bar_w
        bars = ax.bar(
            offsets, means, bar_w * 0.95,
            yerr=stds, ecolor="black", error_kw={"lw": 0.6, "capsize": 2.0},
            color=model_color[model], edgecolor="black", linewidth=0.4,
            label=MODEL_SHORT[model],
        )
        # overlay pct_close_0.3 above each bar
        for xi, m, s, p in zip(offsets, means, stds, pcts):
            ax.text(xi, m + s + 0.012,
                    f"{p*100:.0f}%",
                    ha="center", va="bottom",
                    fontsize=6.5, color="black")

    ax.set_xticks(x_idx)
    ax.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=8)
    ax.set_ylabel("Paired cosine distance (mean +/- std)", fontsize=8)
    ax.set_title("Per-user paired distance between LLM persona and real user embedding"
                 "  (text above bar: % of users within cosine dist <= 0.3)", fontsize=8.5)

    top = max(0.6, ax.get_ylim()[1])
    ax.set_ylim(0, top + 0.1)
    ax.yaxis.grid(True, ls=":", lw=0.4, color="grey", alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.legend(loc="upper right", frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_paired_distance_violin.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig_paired_distance_violin.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ============================================================
# Figure 6: norm ratio bar chart (single column)
# ============================================================
def fig_norm_ratio():
    fig, ax = plt.subplots(1, 1, figsize=(3.3, 2.4))

    n_groups = len(SPLITS)
    n_bars = 2
    bar_w = 0.36
    x_idx = np.arange(n_groups)

    model_color = {
        "Llama-3.1-8B-Instruct": "#d62728",
        "Qwen3-4B-Instruct-2507": "#ff7f0e",
    }

    for j, model in enumerate(MODELS):
        ratios = []
        for split in SPLITS:
            n = GRO[split][model]["embedding_norms"]
            ratios.append(n["llm_mean"] / n["real_mean"])
        offsets = x_idx + (j - 0.5) * bar_w
        ax.bar(offsets, ratios, bar_w * 0.95,
               color=model_color[model], edgecolor="black", linewidth=0.4,
               label=MODEL_SHORT[model])
        for xi, r in zip(offsets, ratios):
            ax.text(xi, r + 0.01, f"{r:.2f}",
                    ha="center", va="bottom", fontsize=6, color="black")

    ax.axhline(1.0, color="black", ls="--", lw=0.6)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("LLM norm / Real norm", fontsize=8)
    ax.set_title("LLM personas under-represent\nthe radius of the preference manifold",
                 fontsize=8.5)

    ax.set_ylim(0, 1.2)
    ax.yaxis.grid(True, ls=":", lw=0.4, color="grey", alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.legend(loc="upper right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_norm_ratio.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig_norm_ratio.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ============================================================
# main
# ============================================================
def main():
    print("Generating figures...")
    fig_fgi_grid()
    print("  [done] fig_fgi_grid")
    fig_coverage_homogeneity()
    print("  [done] fig_coverage_homogeneity")
    fig_local_vs_global()
    print("  [done] fig_local_vs_global")
    fig_umap_combined()
    print("  [done] fig_umap_combined")
    fig_paired_distance_violin()
    print("  [done] fig_paired_distance_violin")
    fig_norm_ratio()
    print("  [done] fig_norm_ratio")
    print(f"All figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
