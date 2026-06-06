"""Build combined dataset from MI + VG + SW.

Concatenates the three category parquets, adds a `category` column to track
provenance, and saves as data/categories/Combined_5core_extended.parquet.

Same user_id appearing in multiple categories is treated as the same person —
their behavioral profile naturally spans all categories they purchased in.
"""
import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+",
                        default=["Musical_Instruments", "Video_Games", "Software"])
    parser.add_argument("--out_name", type=str, default="Combined")
    parser.add_argument("--data_dir", type=str, default="data/categories")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_path = data_dir / f"{args.out_name}_5core_extended.parquet"

    if out_path.exists():
        print(f"Combined parquet already exists: {out_path}")
        df = pd.read_parquet(out_path, columns=["user_id", "parent_asin", "category"])
        print(f"  rows={len(df):,} users={df['user_id'].nunique():,} items={df['parent_asin'].nunique():,}")
        print(f"  per-category: {df['category'].value_counts().to_dict()}")
        return

    dfs = []
    for cat in args.categories:
        cat_path = data_dir / f"{cat}_5core_extended.parquet"
        df = pd.read_parquet(cat_path)
        df["category"] = cat
        print(f"Loaded {cat}: {len(df):,} rows, {df['user_id'].nunique():,} users, "
              f"{df['parent_asin'].nunique():,} items")
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nCombined raw: {len(combined):,} rows")
    print(f"  Unique users: {combined['user_id'].nunique():,}")
    print(f"  Unique items (parent_asin): {combined['parent_asin'].nunique():,}")
    print(f"  Per-category: {combined['category'].value_counts().to_dict()}")
    print(f"  Per-split: {combined['split'].value_counts().to_dict()}")

    print(f"\nSaving -> {out_path}")
    combined.to_parquet(out_path, index=False)
    print(f"Done. File size: {out_path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
