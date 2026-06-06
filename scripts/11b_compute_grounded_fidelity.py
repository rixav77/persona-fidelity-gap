"""Compute paired fidelity metrics between grounded LLM personas and their real user targets."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fidelity import pairwise_cosine_stats, compute_coverage


def paired_cosine_distance(llm_embs: np.ndarray, real_embs: np.ndarray) -> dict:
    norms_llm = np.linalg.norm(llm_embs, axis=1, keepdims=True)
    norms_real = np.linalg.norm(real_embs, axis=1, keepdims=True)
    safe_llm = np.where(norms_llm > 1e-10, norms_llm, 1.0)
    safe_real = np.where(norms_real > 1e-10, norms_real, 1.0)
    cos_sim = np.sum((llm_embs / safe_llm) * (real_embs / safe_real), axis=1)
    cos_dist = 1.0 - cos_sim
    return {
        "mean": float(np.mean(cos_dist)),
        "median": float(np.median(cos_dist)),
        "std": float(np.std(cos_dist)),
        "min": float(np.min(cos_dist)),
        "max": float(np.max(cos_dist)),
        "pct_close_0.5": float(np.mean(cos_dist < 0.5)),
        "pct_close_0.3": float(np.mean(cos_dist < 0.3)),
    }


def paired_l2_distance(llm_embs: np.ndarray, real_embs: np.ndarray) -> dict:
    dists = np.linalg.norm(llm_embs - real_embs, axis=1)
    return {
        "mean": float(np.mean(dists)),
        "median": float(np.median(dists)),
        "std": float(np.std(dists)),
        "min": float(np.min(dists)),
        "max": float(np.max(dists)),
    }


def paired_rank_accuracy(
    llm_embs: np.ndarray,
    real_embs: np.ndarray,
    item_embs_projected: np.ndarray,
    n_triplets: int = 10000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n_users = len(llm_embs)
    n_items = len(item_embs_projected)

    correct = 0
    for _ in range(n_triplets):
        u = rng.integers(n_users)
        i, j = rng.choice(n_items, size=2, replace=False)

        real_score_i = np.dot(real_embs[u], item_embs_projected[i])
        real_score_j = np.dot(real_embs[u], item_embs_projected[j])

        llm_score_i = np.dot(llm_embs[u], item_embs_projected[i])
        llm_score_j = np.dot(llm_embs[u], item_embs_projected[j])

        real_pref = real_score_i > real_score_j
        llm_pref = llm_score_i > llm_score_j

        if real_pref == llm_pref:
            correct += 1

    accuracy = correct / n_triplets
    return {
        "accuracy": float(accuracy),
        "n_triplets": n_triplets,
        "chance": 0.5,
    }


def rating_correlation(
    llm_embs: np.ndarray,
    real_embs: np.ndarray,
    item_embs_projected: np.ndarray,
    n_items_sample: int = 100,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n_users = len(llm_embs)
    n_items = len(item_embs_projected)

    item_idx = rng.choice(n_items, size=min(n_items_sample, n_items), replace=False)
    items_sub = item_embs_projected[item_idx]

    real_scores = real_embs @ items_sub.T
    llm_scores = llm_embs @ items_sub.T

    per_user_corr = []
    for u in range(n_users):
        r_real = real_scores[u]
        r_llm = llm_scores[u]
        if np.std(r_real) < 1e-10 or np.std(r_llm) < 1e-10:
            continue
        corr = np.corrcoef(r_real, r_llm)[0, 1]
        if not np.isnan(corr):
            per_user_corr.append(corr)

    per_user_corr = np.array(per_user_corr)
    return {
        "mean_correlation": float(np.mean(per_user_corr)),
        "median_correlation": float(np.median(per_user_corr)),
        "std_correlation": float(np.std(per_user_corr)),
        "n_valid_users": len(per_user_corr),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--model_short", type=str, required=True,
                        help="Short model name used in filenames, e.g., Llama-3.1-8B-Instruct")
    parser.add_argument("--emb_dir", type=str, default="data/embeddings")
    parser.add_argument("--persona_emb_dir", type=str, default="data/personas/embeddings")
    parser.add_argument("--persona_desc_dir", type=str, default="data/personas/descriptions")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    emb_dir = Path(args.emb_dir)
    persona_emb_dir = Path(args.persona_emb_dir)
    out_dir = Path(args.out_dir) / args.category / args.model_short
    out_dir.mkdir(parents=True, exist_ok=True)

    grounded_path = persona_emb_dir / f"{args.category}_{args.model_short}_persona_embeddings_grounded.npy"
    if not grounded_path.exists():
        print(f"Grounded embeddings not found: {grounded_path}")
        return

    llm_embs = np.load(grounded_path)
    print(f"Grounded LLM embeddings: {llm_embs.shape}")

    real_all = np.load(emb_dir / f"{args.category}_user_embeddings.npy")
    print(f"Real user embeddings: {real_all.shape}")

    mapping_path = Path(args.persona_desc_dir) / f"{args.category}_{args.model_short}_grounded_mapping.json"
    mapping_files = [mapping_path] if mapping_path.exists() else []
    if not mapping_files:
        print("No grounded mapping file found!")
        return
    with open(mapping_files[0]) as f:
        mapping = json.load(f)
    print(f"Mapping: {len(mapping)} entries")

    sorted_keys = sorted(mapping.keys())
    real_indices = [mapping[k]["real_user_idx"] for k in sorted_keys]
    real_paired = real_all[real_indices]
    print(f"Paired real embeddings: {real_paired.shape}")

    print(f"\n{'='*60}")
    print("Paired Fidelity Metrics (Grounded LLM vs Real Targets)")
    print(f"{'='*60}")

    cos_dist = paired_cosine_distance(llm_embs, real_paired)
    print(f"\nPaired Cosine Distance:")
    print(f"  Mean: {cos_dist['mean']:.4f}, Median: {cos_dist['median']:.4f}, Std: {cos_dist['std']:.4f}")
    print(f"  Within 0.5: {cos_dist['pct_close_0.5']:.1%}, Within 0.3: {cos_dist['pct_close_0.3']:.1%}")

    l2_dist = paired_l2_distance(llm_embs, real_paired)
    print(f"\nPaired L2 Distance:")
    print(f"  Mean: {l2_dist['mean']:.4f}, Median: {l2_dist['median']:.4f}, Std: {l2_dist['std']:.4f}")

    norm_llm = np.linalg.norm(llm_embs, axis=1)
    norm_real = np.linalg.norm(real_paired, axis=1)
    norm_stats = {
        "llm_mean": float(np.mean(norm_llm)),
        "llm_std": float(np.std(norm_llm)),
        "real_mean": float(np.mean(norm_real)),
        "real_std": float(np.std(norm_real)),
        "ratio": float(np.mean(norm_llm) / np.mean(norm_real)) if np.mean(norm_real) > 1e-10 else float("inf"),
    }
    print(f"\nEmbedding Norms:")
    print(f"  LLM: {norm_stats['llm_mean']:.4f} +/- {norm_stats['llm_std']:.4f}")
    print(f"  Real: {norm_stats['real_mean']:.4f} +/- {norm_stats['real_std']:.4f}")
    print(f"  Ratio: {norm_stats['ratio']:.2f}x")

    # Project items for rank accuracy and rating correlation
    item_embs_raw = np.load(emb_dir / f"{args.category}_item_embs.npy")
    ckpt_dir = Path(f"checkpoints/{args.category}")
    ckpts = sorted(ckpt_dir.rglob("*.ckpt"))
    if ckpts:
        import re
        def get_acc(p):
            m = re.search(r'acc=([0-9]+\.[0-9]+)', str(p))
            return float(m.group(1)) if m else 0.0
        ckpt_path = str(max(ckpts, key=get_acc))

        from src.embeddings.lightning_module import UserForgeTrainer
        trainer = UserForgeTrainer.load_from_checkpoint(ckpt_path, map_location="cpu")
        trainer.eval()
        model = trainer.model
        model.eval()

        with torch.no_grad():
            raw_tensor = torch.tensor(item_embs_raw, dtype=torch.float32)
            item_projected = model.item_learner(raw_tensor).numpy()

        rank_acc = paired_rank_accuracy(llm_embs, real_paired, item_projected, seed=args.seed)
        print(f"\nPaired Rank Accuracy:")
        print(f"  Accuracy: {rank_acc['accuracy']:.4f} (chance: {rank_acc['chance']:.1f})")

        rating_corr = rating_correlation(llm_embs, real_paired, item_projected, seed=args.seed)
        print(f"\nRating Correlation:")
        print(f"  Mean: {rating_corr['mean_correlation']:.4f}, Median: {rating_corr['median_correlation']:.4f}")
    else:
        rank_acc = None
        rating_corr = None
        print("\nNo checkpoint found — skipping rank accuracy and rating correlation")

    cos_intra_llm = pairwise_cosine_stats(llm_embs, seed=args.seed)
    cos_intra_real = pairwise_cosine_stats(real_paired, seed=args.seed)
    print(f"\nIntra-group Cosine Similarity:")
    print(f"  Grounded LLM: {cos_intra_llm['mean']:.4f} (std {cos_intra_llm['std']:.4f})")
    print(f"  Paired Real:  {cos_intra_real['mean']:.4f} (std {cos_intra_real['std']:.4f})")

    coverage = compute_coverage(real_all, llm_embs, k=5)
    print(f"\nPRDC Coverage (grounded LLM vs full real): {coverage:.4f}")

    output = {
        "category": args.category,
        "n_grounded": int(llm_embs.shape[0]),
        "paired_cosine_distance": cos_dist,
        "paired_l2_distance": l2_dist,
        "embedding_norms": norm_stats,
        "cosine_intra_llm": cos_intra_llm,
        "cosine_intra_real_paired": cos_intra_real,
        "coverage_vs_full_real": float(coverage),
    }
    if rank_acc:
        output["paired_rank_accuracy"] = rank_acc
    if rating_corr:
        output["rating_correlation"] = rating_corr

    out_file = out_dir / "grounded_fidelity_metrics.json"
    with open(out_file, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
