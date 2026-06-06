"""Frechet Preference Distance — Gaussian distributional distance in embedding space."""
import numpy as np
from scipy.linalg import sqrtm


def frechet_preference_distance(
    real: np.ndarray,
    synth: np.ndarray,
) -> float:
    mu_r, mu_s = real.mean(axis=0), synth.mean(axis=0)
    sigma_r = np.cov(real, rowvar=False)
    sigma_s = np.cov(synth, rowvar=False)

    diff = mu_r - mu_s
    covmean = sqrtm(sigma_r @ sigma_s)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fpd = diff @ diff + np.trace(sigma_r + sigma_s - 2 * covmean)
    return float(fpd)
