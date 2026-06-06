"""
Extract user embeddings from a trained UserForge model.

For each user, computes the ideal point using the mean of all item embeddings
as the reference context (consistent extraction, independent of any single review).

Output (in data/embeddings/):
  {category}_user_embeddings.npy    # (n_users, d_pref)
  {category}_prototype_vectors.npy  # (K, d_pref)
  {category}_user_weights.npy       # (n_users, K) softmaxed

Usage:
  python scripts/06_extract_embeddings.py \
    --checkpoint checkpoints/All_Beauty/userforge-epoch=XX-val_acc=X.XXXX.ckpt \
    --category All_Beauty
"""
import argparse
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.embeddings.lightning_module import UserForgeTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="data/embeddings")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    output_dir = Path(args.output_dir) if args.output_dir else cache_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    model_wrapper = UserForgeTrainer.load_from_checkpoint(args.checkpoint, map_location=device)
    model = model_wrapper.model
    model.eval()
    model.to(device)

    user_learner = model.user_learner
    n_users = user_learner.n_users
    k = user_learner.k
    d_pref = user_learner.d_pref

    print(f"  n_users={n_users}, K={k}, d_pref={d_pref}")

    # Load mean item embedding as reference
    item_embs = np.load(cache_dir / f"{args.category}_item_embs.npy")
    mean_item_emb = torch.from_numpy(item_embs.mean(axis=0)).float().to(device)
    print(f"  Mean item embedding computed from {len(item_embs)} items")

    # Extract prototype vectors: apply each projector to mean embedding
    with torch.no_grad():
        ref = mean_item_emb.unsqueeze(0)  # (1, d_input)
        prototypes = torch.stack(
            [proj(ref).squeeze(0) for proj in user_learner.projectors],
            dim=0,
        ).cpu().numpy()  # (K, d_pref)

    # Extract all user embeddings
    print(f"Extracting {n_users} user embeddings ...")
    with torch.no_grad():
        user_embeddings = user_learner.extract_all_embeddings(mean_item_emb)
    user_embeddings = user_embeddings.cpu().numpy()  # (n_users, d_pref)

    # Extract softmaxed user weights
    with torch.no_grad():
        all_idx = torch.arange(n_users, device=device)
        raw_w = user_learner.user_weights(all_idx)  # (n_users, K)
        sfx_w = F.softmax(raw_w / user_learner.sfx_temperature, dim=-1)
    user_weights = sfx_w.cpu().numpy()

    # Save
    cat = args.category
    np.save(output_dir / f"{cat}_user_embeddings.npy", user_embeddings)
    np.save(output_dir / f"{cat}_prototype_vectors.npy", prototypes)
    np.save(output_dir / f"{cat}_user_weights.npy", user_weights)

    print(f"\nSaved to {output_dir}:")
    print(f"  user_embeddings: {user_embeddings.shape}")
    print(f"  prototype_vectors: {prototypes.shape}")
    print(f"  user_weights: {user_weights.shape}")

    # Quick sanity checks
    print(f"\nSanity checks:")
    print(f"  User embedding std per dim: {user_embeddings.std(axis=0).mean():.4f}")
    print(f"  User weight entropy (mean): {-(sfx_w * sfx_w.log()).sum(-1).mean().item():.4f}")
    print(f"  Max weight concentration: {user_weights.max(axis=1).mean():.4f}")
    print("Done!")


if __name__ == "__main__":
    main()
