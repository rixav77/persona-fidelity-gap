"""Embed LLM personas into the user embedding space using trained model."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fidelity.persona_embedder import embed_all_personas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--method", type=str, default="weighted_avg", choices=["optimize", "weighted_avg"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--emb_dir", type=str, default="data/embeddings")
    parser.add_argument("--ratings_dir", type=str, default="data/personas/ratings")
    parser.add_argument("--ratings_file", type=str, default=None)
    parser.add_argument("--strategies", nargs="+", default=["demographic", "backstory"])
    parser.add_argument("--model_short", type=str, required=True,
                        help="Short model name used in filenames, e.g., Llama-3.1-8B-Instruct")
    parser.add_argument("--out_dir", type=str, default="data/personas/embeddings")
    args = parser.parse_args()

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find checkpoint
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        ckpt_dir = Path(f"checkpoints/{args.category}")
        ckpts = sorted(ckpt_dir.rglob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        import re
        def get_acc(p):
            m = re.search(r'acc=([0-9]+\.[0-9]+)', str(p))
            return float(m.group(1)) if m else 0.0
        ckpt_path = str(max(ckpts, key=get_acc))
    print(f"Using checkpoint: {ckpt_path}")

    # Load model
    from src.embeddings.lightning_module import UserForgeTrainer
    trainer = UserForgeTrainer.load_from_checkpoint(ckpt_path, map_location=args.device)
    trainer.eval()
    model = trainer.model
    print(f"Model loaded: user_learner={type(model.user_learner).__name__}, item_learner={type(model.item_learner).__name__}")

    # Load item embeddings
    item_embs = np.load(emb_dir / f"{args.category}_item_embs.npy")
    with open(emb_dir / f"{args.category}_item2idx.json") as f:
        item2idx = json.load(f)
    print(f"Item embeddings: {item_embs.shape}")

    # Find and load ratings
    if args.ratings_file:
        ratings_path = Path(args.ratings_file)
    else:
        ratings_dir = Path(args.ratings_dir)
        rating_files = list(ratings_dir.glob("ssr_ratings_*.parquet"))
        if not rating_files:
            raise FileNotFoundError(f"No rating files found in {ratings_dir}")
        ratings_path = rating_files[0]

    ratings_df = pd.read_parquet(ratings_path)
    print(f"Loaded {len(ratings_df)} ratings from {ratings_path.name}")

    # Filter to items we have embeddings for
    valid_asins = set(item2idx.keys())
    ratings_df = ratings_df[ratings_df["parent_asin"].isin(valid_asins)]
    print(f"Ratings with valid items: {len(ratings_df)}")

    # Embed by strategy
    for strategy in args.strategies:
        strat_ratings = ratings_df[ratings_df["persona_id"].str.startswith(strategy)]
        if len(strat_ratings) == 0:
            continue

        print(f"\nEmbedding {strategy} personas ({strat_ratings['persona_id'].nunique()} personas, method={args.method})...")
        embs = embed_all_personas(
            strat_ratings, item2idx, model, item_embs,
            method=args.method, device=args.device if args.device != "cpu" else "cpu",
        )
        out_file = out_dir / f"{args.category}_{args.model_short}_persona_embeddings_{strategy}.npy"
        np.save(out_file, embs)
        print(f"  -> {embs.shape} saved to {out_file}")

    # Also save combined (only for non-grounded strategies)
    non_grounded = [s for s in args.strategies if s != "grounded"]
    if non_grounded:
        all_embs = []
        for strategy in non_grounded:
            path = out_dir / f"{args.category}_{args.model_short}_persona_embeddings_{strategy}.npy"
            if path.exists():
                all_embs.append(np.load(path))
        if all_embs:
            combined = np.concatenate(all_embs, axis=0)
            np.save(out_dir / f"{args.category}_{args.model_short}_persona_embeddings_all.npy", combined)
            print(f"\nCombined: {combined.shape}")


if __name__ == "__main__":
    main()
