"""Generate LLM personas for the fidelity gap experiment."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fidelity.persona_generator import (
    build_prompts, generate_with_vllm, generate_with_transformers,
    generate_with_api, save_personas,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--strategies", nargs="+", default=["demographic", "backstory"])
    parser.add_argument("--n_personas", type=int, default=100)
    parser.add_argument("--backend", type=str, default="api", choices=["vllm", "transformers", "api"])
    parser.add_argument("--api_base", type=str, default="http://localhost:10000/v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="data/personas/descriptions")
    parser.add_argument("--gpu_mem", type=float, default=0.85)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    model_short = args.model.split("/")[-1]

    for strategy in args.strategies:
        print(f"\n{'='*60}")
        print(f"Generating {args.n_personas} {strategy} personas with {model_short}")
        print(f"{'='*60}")

        prompts = build_prompts(strategy, args.n_personas, seed=args.seed)

        if args.backend == "api":
            results = generate_with_api(args.api_base, args.model, prompts)
        elif args.backend == "vllm":
            results = generate_with_vllm(
                args.model, prompts,
                gpu_memory_utilization=args.gpu_mem,
                seed=args.seed,
            )
        else:
            results = generate_with_transformers(args.model, prompts)

        save_personas(results, out_dir / f"{model_short}_{strategy}.jsonl")

    print("\nDone!")


if __name__ == "__main__":
    main()
