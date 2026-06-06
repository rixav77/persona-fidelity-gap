import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from typing import Optional


def gmm_sampling(
    real_embeddings: np.ndarray,
    n_synth: int = 500,
    n_components: int = 16,
    covariance_type: str = "full",
    pca_dim: Optional[int] = None,
    seed: int = 42,
) -> tuple[np.ndarray, GaussianMixture]:
    data = real_embeddings.copy()
    pca = None

    if pca_dim is not None and pca_dim < data.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=seed)
        data = pca.fit_transform(data)

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        max_iter=500,
        n_init=5,
        random_state=seed,
        reg_covar=1e-6,
    )
    gmm.fit(data)
    synth_data, _ = gmm.sample(n_synth)

    if pca is not None:
        synth_data = pca.inverse_transform(synth_data)

    return synth_data, gmm
