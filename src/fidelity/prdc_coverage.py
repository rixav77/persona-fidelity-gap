"""PRDC Coverage — fraction of real preference space covered by synthetic users."""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def compute_coverage(
    real: np.ndarray,
    synth: np.ndarray,
    k: int = 5,
) -> float:
    nn_real = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn_real.fit(real)
    real_dists, _ = nn_real.kneighbors(real)
    real_radii = real_dists[:, -1]

    nn_synth_to_real = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn_synth_to_real.fit(synth)
    synth_dists, _ = nn_synth_to_real.kneighbors(real)
    synth_nearest = synth_dists[:, 0]

    covered = synth_nearest <= real_radii
    return float(covered.mean())
