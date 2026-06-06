"""Generate grounded LLM personas seeded from real users' behavioral profiles."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fidelity.grounded_profiles import build_grounded_prompts, save_grounded_mapping
from src.fidelity.persona_generator import (
    generate_with_vllm, generate_with_transformers,
    generate_with_api, save_personas,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--backend", type=str, default="api", choices=["vllm", "transformers", "api"])
    parser.add_argument("--api_base", type=str, default="http://localhost:10000/v1")
    parser.add_argument("--n_users", type=int, default=500)
    parser.add_argument("--min_reviews", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="data/personas/descriptions")
    parser.add_argument("--gpu_mem", type=float, default=0.85)
    parser.add_argument("--category_label", type=str, default=None,
                        help="Human-readable category label for prompts; default = category arg with _ -> space")
    parser.add_argument("--show_per_item_category", action="store_true",
                        help="Annotate each item in behavioral profile with its category (use for combined dataset)")
    args = parser.parse_args()

    model_short = args.model.split("/")[-1]
    out_dir = Path(args.out_dir)
    parquet_path = f"data/categories/{args.category}_5core_extended.parquet"
    category_label = args.category_label or args.category.replace("_", " ")

    emb_dir = Path("data/embeddings")
    with open(emb_dir / f"{args.category}_user2idx.json") as f:
        user2idx = json.load(f)

    print(f"{'='*60}")
    print(f"Generating {args.n_users} grounded personas from real users")
    print(f"Model: {model_short}, Min reviews: {args.min_reviews}")
    print(f"Category label in prompts: '{category_label}'")
    print(f"{'='*60}")

    prompts, mapping = build_grounded_prompts(
        parquet_path, user2idx,
        category_label=category_label,
        n=args.n_users, min_reviews=args.min_reviews, seed=args.seed,
        show_per_item_category=args.show_per_item_category,
    )
    print(f"Built {len(prompts)} grounded prompts")

    if args.backend == "api":
        results = generate_with_api(args.api_base, args.model, prompts)
    elif args.backend == "vllm":
        results = generate_with_vllm(
            args.model, prompts,
            gpu_memory_utilization=args.gpu_mem, seed=args.seed,
        )
    else:
        results = generate_with_transformers(args.model, prompts)

    save_personas(results, out_dir / f"{args.category}_{model_short}_grounded.jsonl")
    save_grounded_mapping(mapping, out_dir / f"{args.category}_{model_short}_grounded_mapping.json")

    print(f"\nDone! Generated {len(results)} grounded personas")


if __name__ == "__main__":
    main()
