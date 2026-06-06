"""Sliced Wasserstein Distance using random 1D projections."""
import numpy as np
from scipy.stats import wasserstein_distance


def sliced_wasserstein_distance(
    X: np.ndarray,
    Y: np.ndarray,
    n_projections: int = 500,
    seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    d = X.shape[1]

    directions = rng.standard_normal((n_projections, d))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    total = 0.0
    for direction in directions:
        proj_x = X @ direction
        proj_y = Y @ direction
        total += wasserstein_distance(proj_x, proj_y)

    return float(total / n_projections)
