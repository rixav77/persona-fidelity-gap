"""
Batch encode text fields using sentence-transformers (all-MiniLM-L6-v2).
Produces 384-dimensional embeddings for reviews and items.

Output (in data/embeddings/):
  {category}_review_embs.npy     # (N_reviews, 384)
  {category}_item_embs.npy       # (N_items, 384)
  {category}_review_index.parquet  # row-level metadata
  {category}_user2idx.json       # user_id -> int index
  {category}_item2idx.json       # parent_asin -> int index

Usage:
  python scripts/03_encode_text.py --category All_Beauty
  python scripts/03_encode_text.py --category Arts_Crafts_and_Sewing --gpu 1 --batch_size 1024
"""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_DIM = 384


def build_item_text(row: pd.Series) -> str:
    """Concatenate item metadata fields into a single text string."""
    parts = []
    title = row.get("product_title")
    if pd.notna(title) and str(title).strip():
        parts.append(str(title))

    features = row.get("features")
    if isinstance(features, (list, np.ndarray)) and len(features) > 0:
        parts.append(" ".join(str(f) for f in features[:5]))

    description = row.get("description")
    if isinstance(description, (list, np.ndarray)) and len(description) > 0:
        parts.append(" ".join(str(d) for d in description[:2]))

    return " | ".join(parts) if parts else "Unknown product"


def build_review_text(row: pd.Series) -> str:
    """Concatenate review text, truncated to 512 chars."""
    text = row.get("review_text")
    if pd.notna(text) and str(text).strip():
        return str(text)[:512]
    return "No review text"


def encode_in_chunks(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int,
    device: str,
    desc: str = "Encoding",
) -> np.ndarray:
    """Encode texts in chunks to avoid OOM. Returns (N, 384) float32 array."""
    all_embeddings = []
    chunk_size = 100_000  # process 100K texts at a time

    for start in tqdm(range(0, len(texts), chunk_size), desc=desc):
        chunk = texts[start : start + chunk_size]
        embs = model.encode(
            chunk,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device=device,
        )
        all_embeddings.append(embs)

    return np.concatenate(all_embeddings, axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data/categories")
    parser.add_argument("--output_dir", type=str, default="data/embeddings")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    # Load data
    parquet_path = data_dir / f"{args.category}_5core_extended.parquet"
    print(f"Loading {parquet_path} ...")
    df = pd.read_parquet(parquet_path)
    print(f"  Loaded {len(df)} rows, {df['user_id'].nunique()} users, "
          f"{df['parent_asin'].nunique()} items")

    # Build ID mappings
    user_ids = sorted(df["user_id"].unique())
    user2idx = {uid: i for i, uid in enumerate(user_ids)}

    item_ids = sorted(df["parent_asin"].unique())
    item2idx = {asin: i for i, asin in enumerate(item_ids)}

    # Save mappings
    with open(output_dir / f"{args.category}_user2idx.json", "w") as f:
        json.dump(user2idx, f)
    with open(output_dir / f"{args.category}_item2idx.json", "w") as f:
        json.dump(item2idx, f)
    print(f"  Saved {len(user2idx)} user mappings, {len(item2idx)} item mappings")

    # Build review index (row-level metadata for pair construction)
    review_index = df[["user_id", "parent_asin", "split", "review_rating"]].copy()
    review_index["user_idx"] = review_index["user_id"].map(user2idx)
    review_index["item_idx"] = review_index["parent_asin"].map(item2idx)
    review_index["row_idx"] = np.arange(len(df))
    review_index.to_parquet(output_dir / f"{args.category}_review_index.parquet", index=False)
    print(f"  Saved review index")

    # Load encoder
    print(f"Loading {ENCODER_NAME} on {device} ...")
    model = SentenceTransformer(ENCODER_NAME, device=device)

    # --- Encode review texts ---
    print("Building review texts ...")
    review_texts = [build_review_text(row) for _, row in df.iterrows()]
    print(f"Encoding {len(review_texts)} review texts ...")
    review_embs = encode_in_chunks(model, review_texts, args.batch_size, device, "Reviews")
    np.save(output_dir / f"{args.category}_review_embs.npy", review_embs)
    print(f"  Saved review embeddings: {review_embs.shape}")

    # --- Encode item texts (deduplicated by parent_asin) ---
    print("Building item texts ...")
    items_df = df.drop_duplicates(subset="parent_asin").set_index("parent_asin")
    # Ensure item order matches item2idx
    item_texts = []
    for asin in item_ids:
        if asin in items_df.index:
            item_texts.append(build_item_text(items_df.loc[asin]))
        else:
            item_texts.append("Unknown product")

    print(f"Encoding {len(item_texts)} item texts ...")
    item_embs = encode_in_chunks(model, item_texts, args.batch_size, device, "Items")
    np.save(output_dir / f"{args.category}_item_embs.npy", item_embs)
    print(f"  Saved item embeddings: {item_embs.shape}")

    print("Done!")


if __name__ == "__main__":
    main()
