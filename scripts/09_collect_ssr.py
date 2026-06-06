"""Collect SSR ratings: each persona rates probe items."""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fidelity.probe_selector import select_probe_items
from src.fidelity.ssr_protocol import collect_ssr_vllm, collect_ssr_transformers, collect_ssr_api


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--backend", type=str, default="api", choices=["vllm", "transformers", "api"])
    parser.add_argument("--api_base", type=str, default="http://localhost:10000/v1")
    parser.add_argument("--n_probes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--emb_dir", type=str, default="data/embeddings")
    parser.add_argument("--persona_dir", type=str, default="data/personas/descriptions")
    parser.add_argument("--out_dir", type=str, default="data/personas/ratings")
    parser.add_argument("--gpu_mem", type=float, default=0.85)
    parser.add_argument("--strategies", nargs="+", default=["demographic", "backstory"])
    parser.add_argument("--out_suffix", type=str, default="")
    parser.add_argument("--category_label", type=str, default=None,
                        help="Default category label for SSR prompts; default = category arg with _ -> space")
    args = parser.parse_args()

    category_label = args.category_label or args.category.replace("_", " ")

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load item data
    item_embs = np.load(emb_dir / f"{args.category}_item_embs.npy")
    with open(emb_dir / f"{args.category}_item2idx.json") as f:
        item2idx = json.load(f)

    parquet_path = f"data/categories/{args.category}_5core_extended.parquet"

    # Select probe items
    probe_path = out_dir / f"{args.category}_probe_items.parquet"
    if probe_path.exists():
        print(f"Loading existing probe items from {probe_path}")
        probe_items = pd.read_parquet(probe_path)
    else:
        print(f"Selecting {args.n_probes} probe items...")
        probe_items = select_probe_items(parquet_path, item_embs, item2idx, n_probes=args.n_probes, seed=args.seed)
        probe_items.to_parquet(probe_path, index=False)
        print(f"Saved probe items -> {probe_path}")

    print(f"Probe items: {len(probe_items)} items across tiers: {probe_items['tier'].value_counts().to_dict()}")

    # Load all persona files
    model_short = args.model.split("/")[-1]
    persona_dir = Path(args.persona_dir)
    all_personas = []
    for strategy in args.strategies:
        # Try category-prefixed file first (new convention), fall back to old format
        pfile = persona_dir / f"{args.category}_{model_short}_{strategy}.jsonl"
        if not pfile.exists():
            pfile = persona_dir / f"{model_short}_{strategy}.jsonl"
        if pfile.exists():
            with open(pfile) as f:
                personas = [json.loads(line) for line in f]
            all_personas.extend(personas)
            print(f"Loaded {len(personas)} {strategy} personas from {pfile.name}")

    if not all_personas:
        print("No persona files found! Run 08_generate_personas.py first.")
        return

    # Collect SSR ratings
    print(f"\nCollecting SSR ratings: {len(all_personas)} personas x {len(probe_items)} items = {len(all_personas) * len(probe_items)} ratings")

    print(f"Category label for SSR prompts: '{category_label}'")
    if args.backend == "api":
        ratings_df = collect_ssr_api(args.api_base, args.model, all_personas, probe_items,
                                     category_label=category_label)
    elif args.backend == "vllm":
        ratings_df = collect_ssr_vllm(args.model, all_personas, probe_items,
                                      category_label=category_label,
                                      gpu_memory_utilization=args.gpu_mem)
    else:
        ratings_df = collect_ssr_transformers(args.model, all_personas, probe_items,
                                              category_label=category_label)

    # Save
    out_file = out_dir / f"ssr_ratings_{args.category}_{model_short}{args.out_suffix}.parquet"
    ratings_df.to_parquet(out_file, index=False)
    print(f"\nSaved {len(ratings_df)} ratings -> {out_file}")

    # Quick stats
    print(f"\nRating distribution:")
    print(ratings_df["rating"].value_counts().sort_index())
    print(f"Mean: {ratings_df['rating'].mean():.2f}, Std: {ratings_df['rating'].std():.2f}")


if __name__ == "__main__":
    main()
