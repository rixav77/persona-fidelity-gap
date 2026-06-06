"""
Construct pairwise preference training data from Amazon Reviews.

For each user in each split:
  - Take all pairs (a, b) where rating(a) > rating(b)
  - Canonicalize: item_a is always preferred
  - Cap at max_pairs_per_user to avoid quadratic blowup

Output (in data/embeddings/):
  {category}_pairs_train.parquet
  {category}_pairs_valid.parquet
  {category}_pairs_test.parquet

Columns: user_idx(int32), ctx_row(int64), item_a_idx(int32), item_b_idx(int32), rating_diff(float32)

Usage:
  python scripts/04_construct_pairs.py --category All_Beauty
  python scripts/04_construct_pairs.py --category Arts_Crafts_and_Sewing --max_pairs 50
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
from tqdm import tqdm


def construct_pairs_for_user(
    user_rows: pd.DataFrame,
    max_pairs: int,
    min_diff: float,
    rng: np.random.Generator,
) -> list[dict]:
    """Construct canonicalized pairwise preferences for a single user."""
    items = user_rows[["row_idx", "item_idx", "review_rating"]].values
    if len(items) < 2:
        return []

    pairs = []
    for (row_a, item_a, rat_a), (row_b, item_b, rat_b) in combinations(items, 2):
        diff = rat_a - rat_b
        if abs(diff) < min_diff:
            continue
        # Canonicalize: a is always preferred
        if diff > 0:
            pairs.append({
                "ctx_row": int(row_a),
                "item_a_idx": int(item_a),
                "item_b_idx": int(item_b),
                "rating_diff": float(diff),
            })
        else:
            pairs.append({
                "ctx_row": int(row_b),
                "item_a_idx": int(item_b),
                "item_b_idx": int(item_a),
                "rating_diff": float(-diff),
            })

    # Subsample if too many
    if len(pairs) > max_pairs:
        indices = rng.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[i] for i in indices]

    return pairs


def construct_pairs_for_split(
    review_index: pd.DataFrame,
    split: str,
    max_pairs: int,
    min_diff: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Construct pairs for all users in a given split."""
    split_df = review_index[review_index["split"] == split]
    rng = np.random.default_rng(seed)

    all_pairs = []
    for user_idx, group in tqdm(
        split_df.groupby("user_idx"),
        desc=f"Pairs ({split})",
        mininterval=1.0,
    ):
        user_pairs = construct_pairs_for_user(group, max_pairs, min_diff, rng)
        for p in user_pairs:
            p["user_idx"] = int(user_idx)
        all_pairs.extend(user_pairs)

    if not all_pairs:
        return pd.DataFrame(columns=["user_idx", "ctx_row", "item_a_idx", "item_b_idx", "rating_diff"])

    pairs_df = pd.DataFrame(all_pairs)
    # Compact dtypes
    pairs_df["user_idx"] = pairs_df["user_idx"].astype(np.int32)
    pairs_df["ctx_row"] = pairs_df["ctx_row"].astype(np.int64)
    pairs_df["item_a_idx"] = pairs_df["item_a_idx"].astype(np.int32)
    pairs_df["item_b_idx"] = pairs_df["item_b_idx"].astype(np.int32)
    pairs_df["rating_diff"] = pairs_df["rating_diff"].astype(np.float32)
    return pairs_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, default="data/embeddings")
    parser.add_argument("--max_pairs", type=int, default=50)
    parser.add_argument("--min_diff", type=float, default=1.0)
    parser.add_argument("--val_frac", type=float, default=0.1,
                        help="Fraction of training pairs to hold out for validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)

    # Load review index
    index_path = cache_dir / f"{args.category}_review_index.parquet"
    print(f"Loading review index from {index_path} ...")
    review_index = pd.read_parquet(index_path)
    print(f"  {len(review_index)} rows, {review_index['user_idx'].nunique()} users")

    # With last-out splits, valid/test only have 1 item per user -> 0 within-split pairs.
    # Strategy: construct pairs from training split, then split pairs into train/valid.
    # Also construct test pairs from all data for final evaluation.
    print("\n--- Constructing pairs from training split ---")
    all_train_pairs = construct_pairs_for_split(
        review_index, "train", args.max_pairs, args.min_diff, args.seed,
    )
    print(f"  Total training pairs: {len(all_train_pairs)}")

    # Split into train/valid
    rng = np.random.default_rng(args.seed)
    n_val = int(len(all_train_pairs) * args.val_frac)
    indices = rng.permutation(len(all_train_pairs))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_pairs = all_train_pairs.iloc[train_idx].reset_index(drop=True)
    valid_pairs = all_train_pairs.iloc[val_idx].reset_index(drop=True)

    # Save train/valid
    train_path = cache_dir / f"{args.category}_pairs_train.parquet"
    valid_path = cache_dir / f"{args.category}_pairs_valid.parquet"
    train_pairs.to_parquet(train_path, index=False)
    valid_pairs.to_parquet(valid_path, index=False)
    print(f"  train: {len(train_pairs)} pairs -> {train_path}")
    print(f"  valid: {len(valid_pairs)} pairs -> {valid_path}")

    # Test pairs: construct from ALL interactions (cross-split) for final eval
    print("\n--- Constructing test pairs from all data ---")
    # Temporarily set all splits to "all"
    review_all = review_index.copy()
    review_all["split"] = "all"
    test_pairs = construct_pairs_for_split(
        review_all, "all", args.max_pairs, args.min_diff, args.seed + 1,
    )
    test_path = cache_dir / f"{args.category}_pairs_test.parquet"
    test_pairs.to_parquet(test_path, index=False)
    print(f"  test: {len(test_pairs)} pairs -> {test_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
