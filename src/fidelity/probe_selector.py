"""Select stratified probe items for SSR protocol."""
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans


def select_probe_items(
    parquet_path: str,
    item_embs: np.ndarray,
    item2idx: dict,
    n_probes: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.read_parquet(parquet_path)

    # Build item metadata: one row per item
    item_cols = ["parent_asin", "product_title"]
    if "description" in df.columns:
        item_cols.append("description")
    if "features" in df.columns:
        item_cols.append("features")
    if "price" in df.columns:
        item_cols.append("price")

    items = df.drop_duplicates(subset="parent_asin")[item_cols].copy()
    items = items[items["parent_asin"].isin(item2idx)].reset_index(drop=True)

    # Popularity tiers based on review count
    review_counts = df.groupby("parent_asin").size().reset_index(name="n_reviews")
    items = items.merge(review_counts, on="parent_asin")

    q50, q90 = items["n_reviews"].quantile([0.5, 0.9])
    items["tier"] = "tail"
    items.loc[items["n_reviews"] > q50, "tier"] = "torso"
    items.loc[items["n_reviews"] > q90, "tier"] = "head"

    # Get embeddings for items
    emb_indices = [item2idx[asin] for asin in items["parent_asin"]]
    item_vecs = item_embs[emb_indices]

    # Use KMeans on item embeddings for semantic diversity
    n_clusters = min(n_probes, len(items))
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3)
    labels = kmeans.fit_predict(item_vecs)
    items["cluster"] = labels

    # Select one item per cluster, stratified by tier
    selected = []
    tier_targets = {"head": int(n_probes * 0.2), "torso": int(n_probes * 0.4), "tail": int(n_probes * 0.4)}

    for tier, n_target in tier_targets.items():
        tier_items = items[items["tier"] == tier]
        if len(tier_items) == 0:
            continue
        tier_clusters = tier_items["cluster"].unique()
        n_per_cluster = max(1, n_target // len(tier_clusters))

        for cluster_id in tier_clusters:
            cluster_items = tier_items[tier_items["cluster"] == cluster_id]
            n_pick = min(n_per_cluster, len(cluster_items))
            picked = cluster_items.sample(n=n_pick, random_state=rng.integers(2**31))
            selected.append(picked)

    result = pd.concat(selected).drop_duplicates(subset="parent_asin")

    if len(result) > n_probes:
        result = result.sample(n=n_probes, random_state=seed)
    elif len(result) < n_probes:
        remaining = items[~items["parent_asin"].isin(result["parent_asin"])]
        if len(remaining) > 0:
            extra = remaining.sample(n=min(n_probes - len(result), len(remaining)), random_state=seed)
            result = pd.concat([result, extra])

    result["emb_idx"] = [item2idx[asin] for asin in result["parent_asin"]]
    return result.reset_index(drop=True)
