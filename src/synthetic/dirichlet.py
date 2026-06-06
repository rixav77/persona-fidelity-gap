import numpy as np
from sklearn.neighbors import NearestNeighbors


def dirichlet_interpolation(
    real_embeddings: np.ndarray,
    n_synth: int = 500,
    n_anchors: int = 3,
    beta: float = 1.0,
    seed: int = 42,
    anchor_selection: str = "random",
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N_real, d = real_embeddings.shape
    synth = np.zeros((n_synth, d))

    if anchor_selection == "knn":
        nn_model = NearestNeighbors(n_neighbors=n_anchors, metric="cosine")
        nn_model.fit(real_embeddings)

    for i in range(n_synth):
        if anchor_selection == "random":
            idx = rng.choice(N_real, size=n_anchors, replace=False)
        elif anchor_selection == "knn":
            seed_idx = rng.integers(0, N_real)
            _, idx = nn_model.kneighbors(real_embeddings[seed_idx:seed_idx+1])
            idx = idx[0]
        else:
            raise ValueError(f"Unknown anchor_selection: {anchor_selection}")

        alpha = rng.dirichlet(np.full(n_anchors, beta))
        synth[i] = alpha @ real_embeddings[idx]

    return synth
