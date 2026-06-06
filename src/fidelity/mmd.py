"""Maximum Mean Discrepancy with RBF kernel."""
import numpy as np
from scipy.spatial.distance import cdist


def _rbf_kernel(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    dists = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-dists / (2 * sigma ** 2))


def mmd_squared(
    X: np.ndarray,
    Y: np.ndarray,
    sigma: float | None = None,
) -> float:
    if sigma is None:
        XY = np.vstack([X, Y])
        dists = cdist(XY, XY, metric="sqeuclidean")
        sigma = np.sqrt(np.median(dists[dists > 0]) / 2)

    Kxx = _rbf_kernel(X, X, sigma)
    Kyy = _rbf_kernel(Y, Y, sigma)
    Kxy = _rbf_kernel(X, Y, sigma)

    n, m = len(X), len(Y)
    np.fill_diagonal(Kxx, 0)
    np.fill_diagonal(Kyy, 0)

    return float(Kxx.sum() / (n * (n - 1)) + Kyy.sum() / (m * (m - 1)) - 2 * Kxy.mean())


def mmd_permutation_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_permutations: int = 1000,
    sigma: float | None = None,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    observed = mmd_squared(X, Y, sigma=sigma)

    XY = np.vstack([X, Y])
    n = len(X)
    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(len(XY))
        X_perm, Y_perm = XY[perm[:n]], XY[perm[n:]]
        if mmd_squared(X_perm, Y_perm, sigma=sigma) >= observed:
            count += 1

    p_value = (count + 1) / (n_permutations + 1)
    return observed, p_value
