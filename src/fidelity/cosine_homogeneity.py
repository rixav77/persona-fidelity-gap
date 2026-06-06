"""Pairwise cosine similarity analysis for homogeneity detection."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def pairwise_cosine_stats(
    embeddings: np.ndarray,
    max_pairs: int = 5000,
    seed: int = 42,
) -> dict:
    n = len(embeddings)
    if n <= 200:
        sim_matrix = cosine_similarity(embeddings)
        upper = sim_matrix[np.triu_indices(n, k=1)]
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=min(n, 500), replace=False)
        sub = embeddings[idx]
        sim_matrix = cosine_similarity(sub)
        upper = sim_matrix[np.triu_indices(len(sub), k=1)]

    return {
        "mean": float(np.mean(upper)),
        "std": float(np.std(upper)),
        "median": float(np.median(upper)),
        "min": float(np.min(upper)),
        "max": float(np.max(upper)),
        "q25": float(np.percentile(upper, 25)),
        "q75": float(np.percentile(upper, 75)),
    }
