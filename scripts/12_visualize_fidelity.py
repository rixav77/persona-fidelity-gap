"""Visualize fidelity gap metrics."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--model_short", type=str, required=True,
                        help="Short model name used in filenames, e.g., Llama-3.1-8B-Instruct")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--emb_dir", type=str, default="data/embeddings")
    parser.add_argument("--synth_dir", type=str, default="data/synthetic")
    parser.add_argument("--persona_emb_dir", type=str, default="data/personas/embeddings")
    parser.add_argument("--n_real_subsample", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(args.results_dir) / args.category / args.model_short
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load metrics
    with open(results_dir / "fidelity_metrics.json") as f:
        data = json.load(f)

    metrics = data["metrics"]
    fgi = data["fgi"]

    # --- Figure 1: Coverage bar chart ---
    labels = [m["label"] for m in metrics]
    coverages = [m["coverage"] for m in metrics]

    colors = []
    for label in labels:
        if "real" in label:
            colors.append("#4CAF50")
        elif "synthetic" in label:
            colors.append("#2196F3")
        elif "llm" in label:
            colors.append("#F44336")
        else:
            colors.append("#9E9E9E")

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(labels)), coverages, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("PRDC Coverage")
    ax.set_title(f"Preference Space Coverage — {args.category}")
    ax.set_ylim(0, 1.1)
    for bar, val in zip(bars, coverages):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "coverage_comparison.png", dpi=150)
    plt.close()
    print(f"Saved coverage_comparison.png")

    # --- Figure 2: Cosine similarity comparison ---
    labels_cos = [m["label"] for m in metrics]
    cos_means = [m["cosine_mean"] for m in metrics]
    cos_stds = [m["cosine_std"] for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(labels_cos)), cos_means, yerr=cos_stds, color=colors, capsize=3)
    ax.set_xticks(range(len(labels_cos)))
    ax.set_xticklabels(labels_cos, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Mean Pairwise Cosine Similarity")
    ax.set_title(f"Intra-group Homogeneity — {args.category}")
    ax.axhline(y=data["real_cosine_stats"]["mean"], color="green", linestyle="--",
               alpha=0.7, label=f"Real users (full): {data['real_cosine_stats']['mean']:.4f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "cosine_homogeneity.png", dpi=150)
    plt.close()
    print(f"Saved cosine_homogeneity.png")

    # --- Figure 3: FGI bar chart ---
    fgi_labels = [f["label"] for f in fgi if f["label"] not in ("real_subsample", "random_baseline")]
    fgi_metrics_names = ["fgi_fpd", "fgi_mmd", "fgi_coverage", "fgi_swd"]
    fgi_display = ["FPD", "MMD", "Coverage", "SWD"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(fgi_labels))
    width = 0.2

    fgi_filtered = [f for f in fgi if f["label"] not in ("real_subsample", "random_baseline")]

    for i, (metric_key, display) in enumerate(zip(fgi_metrics_names, fgi_display)):
        values = [f.get(metric_key, 0) for f in fgi_filtered]
        values = [min(v, 2.0) for v in values]  # clip for display
        ax.bar(x + i * width, values, width, label=display)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(fgi_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Fidelity Gap Index")
    ax.set_title(f"Normalized Fidelity Gap — {args.category}")
    ax.axhline(y=0, color="green", linestyle="-", alpha=0.3)
    ax.axhline(y=1, color="red", linestyle="--", alpha=0.3, label="Random baseline")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fgi_comparison.png", dpi=150)
    plt.close()
    print(f"Saved fgi_comparison.png")

    # --- Figure 4: Multi-metric summary table ---
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis("off")
    headers = ["Condition", "FPD", "MMD", "p-value", "Coverage", "SWD", "Cos Mean"]
    rows = []
    for m in metrics:
        rows.append([
            m["label"],
            f"{m['fpd']:.2f}",
            f"{m['mmd']:.6f}",
            f"{m.get('mmd_p_value', 'N/A'):.4f}" if isinstance(m.get('mmd_p_value'), float) else "N/A",
            f"{m['coverage']:.4f}",
            f"{m['swd']:.4f}",
            f"{m['cosine_mean']:.4f}",
        ])

    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.5)
    ax.set_title(f"Fidelity Metrics Summary — {args.category}", fontsize=12, pad=20)
    plt.tight_layout()
    plt.savefig(fig_dir / "metrics_table.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved metrics_table.png")

    # --- Figure 5: UMAP (if umap available) ---
    try:
        from umap import UMAP

        rng = np.random.default_rng(args.seed)
        emb_dir = Path(args.emb_dir)
        synth_dir = Path(args.synth_dir) / args.category

        real_all = np.load(emb_dir / f"{args.category}_user_embeddings.npy")
        real_idx = rng.choice(len(real_all), size=min(args.n_real_subsample, len(real_all)), replace=False)
        real_sub = real_all[real_idx]

        all_points = [real_sub]
        all_labels_list = ["Real Users"] * len(real_sub)
        all_colors_list = ["#BDBDBD"] * len(real_sub)

        for method, color in [("dirichlet", "#1565C0"), ("gmm", "#42A5F5"), ("prototype", "#90CAF9")]:
            path = synth_dir / f"{method}_embeddings.npy"
            if path.exists():
                embs = np.load(path)
                all_points.append(embs)
                all_labels_list.extend([f"Synth-{method}"] * len(embs))
                all_colors_list.extend([color] * len(embs))

        persona_dir = Path(args.persona_emb_dir)
        for strategy, color in [("demographic", "#E53935"), ("backstory", "#FF7043"), ("grounded", "#7B1FA2")]:
            path = persona_dir / f"{args.category}_{args.model_short}_persona_embeddings_{strategy}.npy"
            if path.exists():
                embs = np.load(path)
                all_points.append(embs)
                all_labels_list.extend([f"LLM-{strategy}"] * len(embs))
                all_colors_list.extend([color] * len(embs))

        combined = np.vstack(all_points)
        reducer = UMAP(n_components=2, random_state=args.seed, n_neighbors=15, min_dist=0.1)
        coords = reducer.fit_transform(combined)

        fig, ax = plt.subplots(figsize=(10, 8))
        unique_labels = list(dict.fromkeys(all_labels_list))
        for label in unique_labels:
            mask = [l == label for l in all_labels_list]
            idx = np.array(mask)
            alpha = 0.3 if label == "Real Users" else 0.7
            size = 5 if label == "Real Users" else 20
            color = [all_colors_list[i] for i, m in enumerate(mask) if m][0]
            ax.scatter(coords[idx, 0], coords[idx, 1], c=color, s=size, alpha=alpha, label=label)

        ax.legend(fontsize=9, markerscale=2)
        ax.set_title(f"UMAP — Real vs. Synthetic vs. LLM Personas — {args.category}")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        plt.tight_layout()
        plt.savefig(fig_dir / "umap_scatter.png", dpi=150)
        plt.close()
        print(f"Saved umap_scatter.png")
    except ImportError:
        print("umap-learn not installed, skipping UMAP plot")

    print(f"\nAll figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
