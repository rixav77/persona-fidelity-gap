"""Compute fidelity gap metrics between real, synthetic, and LLM persona embeddings."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fidelity import (
    frechet_preference_distance,
    mmd_squared,
    mmd_permutation_test,
    pairwise_cosine_stats,
    compute_coverage,
    sliced_wasserstein_distance,
)


def compute_all_metrics(
    real: np.ndarray,
    target: np.ndarray,
    label: str,
    n_mmd_perms: int = 500,
) -> dict:
    print(f"  Computing metrics for {label} ({target.shape[0]} points)...")
    fpd = frechet_preference_distance(real, target)
    mmd, mmd_p = mmd_permutation_test(real, target, n_permutations=n_mmd_perms)
    coverage = compute_coverage(real, target, k=5)
    swd = sliced_wasserstein_distance(real, target)
    cosine = pairwise_cosine_stats(target)

    return {
        "label": label,
        "n_samples": int(target.shape[0]),
        "fpd": fpd,
        "mmd": mmd,
        "mmd_p_value": mmd_p,
        "coverage": coverage,
        "swd": swd,
        "cosine_mean": cosine["mean"],
        "cosine_std": cosine["std"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--model_short", type=str, required=True,
                        help="Short model name used in filenames, e.g., Llama-3.1-8B-Instruct")
    parser.add_argument("--n_real_subsample", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--emb_dir", type=str, default="data/embeddings")
    parser.add_argument("--synth_dir", type=str, default="data/synthetic")
    parser.add_argument("--persona_emb_dir", type=str, default="data/personas/embeddings")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    emb_dir = Path(args.emb_dir)
    synth_dir = Path(args.synth_dir) / args.category
    out_dir = Path(args.out_dir) / args.category / args.model_short
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load real user embeddings and subsample
    real_all = np.load(emb_dir / f"{args.category}_user_embeddings.npy")
    idx = rng.choice(len(real_all), size=min(args.n_real_subsample, len(real_all)), replace=False)
    real = real_all[idx]
    print(f"Real users: {real_all.shape[0]} total, subsampled {real.shape[0]}")

    # Real cosine stats (full population sample)
    real_cosine = pairwise_cosine_stats(real_all, seed=args.seed)
    print(f"Real user cosine similarity: mean={real_cosine['mean']:.4f}, std={real_cosine['std']:.4f}")

    results = []

    # Real subsample baseline (bootstrap)
    idx2 = rng.choice(len(real_all), size=min(args.n_real_subsample, len(real_all)), replace=False)
    real2 = real_all[idx2]
    results.append(compute_all_metrics(real, real2, "real_subsample"))

    # Synthetic methods
    for method in ["dirichlet", "gmm", "prototype"]:
        path = synth_dir / f"{method}_embeddings.npy"
        if path.exists():
            synth = np.load(path)
            results.append(compute_all_metrics(real, synth, f"synthetic_{method}"))

    # LLM persona embeddings (if available)
    persona_dir = Path(args.persona_emb_dir)
    for strategy in ["demographic", "backstory", "grounded", "all"]:
        path = persona_dir / f"{args.category}_{args.model_short}_persona_embeddings_{strategy}.npy"
        if path.exists():
            persona_embs = np.load(path)
            results.append(compute_all_metrics(real, persona_embs, f"llm_{strategy}"))

    # Random baseline
    rand_embs = rng.standard_normal((args.n_real_subsample, real.shape[1]))
    rand_embs = rand_embs * real_all.std(axis=0) + real_all.mean(axis=0)
    results.append(compute_all_metrics(real, rand_embs, "random_baseline"))

    # Compute FGI (normalized fidelity gap index)
    baseline = {k: v for k, v in results[0].items()}  # real_subsample
    random_res = {k: v for k, v in results[-1].items()}  # random_baseline

    fgi_results = []
    for r in results:
        fgi = {}
        fgi["label"] = r["label"]
        for metric in ["fpd", "mmd", "swd"]:
            denom = random_res[metric] - baseline[metric]
            if abs(denom) > 1e-10:
                fgi[f"fgi_{metric}"] = (r[metric] - baseline[metric]) / denom
            else:
                fgi[f"fgi_{metric}"] = 0.0
        # Coverage FGI is inverted (higher coverage = better)
        cov_denom = baseline["coverage"] - random_res["coverage"]
        if abs(cov_denom) > 1e-10:
            fgi["fgi_coverage"] = (baseline["coverage"] - r["coverage"]) / cov_denom
        else:
            fgi["fgi_coverage"] = 0.0
        fgi_results.append(fgi)

    # Save
    output = {
        "category": args.category,
        "n_real_total": int(real_all.shape[0]),
        "n_real_subsample": int(real.shape[0]),
        "real_cosine_stats": real_cosine,
        "metrics": results,
        "fgi": fgi_results,
    }

    out_file = out_dir / "fidelity_metrics.json"
    with open(out_file, "w") as f:
        json.dump(output, f, indent=2)

    # Print summary table
    print(f"\n{'='*80}")
    print(f"Fidelity Metrics Summary — {args.category}")
    print(f"{'='*80}")
    print(f"{'Condition':<25} {'FPD':>10} {'MMD':>10} {'Coverage':>10} {'SWD':>10} {'Cos Mean':>10}")
    print("-" * 80)
    for r in results:
        print(f"{r['label']:<25} {r['fpd']:>10.2f} {r['mmd']:>10.6f} {r['coverage']:>10.4f} {r['swd']:>10.4f} {r['cosine_mean']:>10.4f}")

    print(f"\nFGI (0=same as real, 1=same as random):")
    print(f"{'Condition':<25} {'FGI_FPD':>10} {'FGI_MMD':>10} {'FGI_Cov':>10} {'FGI_SWD':>10}")
    print("-" * 65)
    for fg in fgi_results:
        print(f"{fg['label']:<25} {fg.get('fgi_fpd',0):>10.4f} {fg.get('fgi_mmd',0):>10.4f} {fg.get('fgi_coverage',0):>10.4f} {fg.get('fgi_swd',0):>10.4f}")

    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
