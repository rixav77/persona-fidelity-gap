import numpy as np


def prototype_perturbation(
    prototype_vectors: np.ndarray,
    n_synth: int = 500,
    alpha: float = 1.0,
    sigma: float = 0.01,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    K, d = prototype_vectors.shape

    weights = rng.dirichlet(np.full(K, alpha), size=n_synth)
    embeddings = weights @ prototype_vectors
    embeddings += rng.normal(0, sigma, size=(n_synth, d))

    return embeddings, weights
