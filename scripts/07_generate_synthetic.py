"""Generate synthetic users via 3 methods: Dirichlet, GMM, Prototype perturbation."""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.synthetic import dirichlet_interpolation, gmm_sampling, prototype_perturbation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--n_synth", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--emb_dir", type=str, default="data/embeddings")
    parser.add_argument("--out_dir", type=str, default="data/synthetic")
    args = parser.parse_args()

    emb_dir = Path(args.emb_dir)
    out_dir = Path(args.out_dir) / args.category
    out_dir.mkdir(parents=True, exist_ok=True)

    user_embs = np.load(emb_dir / f"{args.category}_user_embeddings.npy")
    prototypes = np.load(emb_dir / f"{args.category}_prototype_vectors.npy")
    print(f"Loaded {user_embs.shape[0]} real users ({user_embs.shape[1]}d), {prototypes.shape[0]} prototypes")

    # Dirichlet interpolation
    print("Generating Dirichlet synthetic users...")
    dir_embs = dirichlet_interpolation(user_embs, n_synth=args.n_synth, seed=args.seed)
    np.save(out_dir / "dirichlet_embeddings.npy", dir_embs)
    print(f"  -> {dir_embs.shape}")

    # GMM sampling
    print("Generating GMM synthetic users...")
    gmm_embs, gmm_model = gmm_sampling(user_embs, n_synth=args.n_synth, seed=args.seed)
    np.save(out_dir / "gmm_embeddings.npy", gmm_embs)
    print(f"  -> {gmm_embs.shape}, BIC={gmm_model.bic(user_embs):.0f}")

    # Prototype perturbation
    print("Generating Prototype synthetic users...")
    proto_embs, proto_weights = prototype_perturbation(prototypes, n_synth=args.n_synth, seed=args.seed)
    np.save(out_dir / "prototype_embeddings.npy", proto_embs)
    np.save(out_dir / "prototype_weights.npy", proto_weights)
    print(f"  -> {proto_embs.shape}")

    # Combined
    all_synth = np.concatenate([dir_embs, gmm_embs, proto_embs], axis=0)
    np.save(out_dir / "all_synthetic_embeddings.npy", all_synth)
    print(f"\nTotal synthetic users: {all_synth.shape[0]}")


if __name__ == "__main__":
    main()
