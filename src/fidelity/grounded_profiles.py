"""Build grounded persona prompts from real users' behavioral profiles."""
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path


GROUNDED_SYSTEM_TEMPLATE = """You are tasked with creating a realistic consumer persona based on
a real person's purchase history. The following data shows their actual shopping behavior
in {category_label}. Generate a detailed persona that faithfully reflects this
person's tastes, priorities, and decision-making style. Do NOT invent preferences
that contradict the evidence. Stay grounded in what the data reveals."""

GROUNDED_USER_TEMPLATE = """Here is a real consumer's purchase and review history:

{behavioral_profile}

Based on this behavioral evidence, write a detailed consumer persona (150-250 words)
that captures:
1. Their interests and expertise level relevant to {category_label}
2. Brand preferences and product priorities
3. Price sensitivity and decision-making style
4. What they value most when shopping in this domain
5. Any quirks or strong opinions evident in their reviews

The persona should read like a description of a real person, not a data summary."""


def sample_grounded_users(
    parquet_path: str,
    user2idx: dict,
    n: int = 500,
    min_reviews: int = 10,
    seed: int = 42,
) -> tuple[list[str], dict]:
    rng = random.Random(seed)
    df = pd.read_parquet(parquet_path)

    user_counts = df.groupby("user_id").size()
    eligible = [uid for uid in user_counts[user_counts >= min_reviews].index if uid in user2idx]

    if len(eligible) < n:
        print(f"Warning: only {len(eligible)} users with >={min_reviews} reviews (requested {n})")
        n = len(eligible)

    sampled = rng.sample(eligible, n)

    mapping = {}
    for i, uid in enumerate(sampled):
        mapping[f"grounded_{i:04d}"] = {
            "real_user_id": uid,
            "real_user_idx": user2idx[uid],
        }

    return sampled, mapping


def build_behavioral_profile(
    user_df: pd.DataFrame,
    category_label: str = "this category",
    max_items: int = 20,
    show_per_item_category: bool = False,
) -> str:
    user_df = user_df.sort_values("review_rating", ascending=False)
    n_items = len(user_df)

    lines = [f"PURCHASE HISTORY ({n_items} items in {category_label}):"]

    for _, row in user_df.head(max_items).iterrows():
        title = str(row.get("product_title", "Unknown"))[:80]
        rating = row["review_rating"]
        review = str(row.get("review_text", ""))
        cat_tag = ""
        if show_per_item_category and "category" in row:
            cat_tag = f" ({row['category'].replace('_', ' ')})"
        if review and review != "nan":
            excerpt = review[:150].strip()
            if len(review) > 150:
                excerpt += "..."
            lines.append(f'[{rating:.0f}]{cat_tag} {title}')
            lines.append(f'  "{excerpt}"')
        else:
            lines.append(f'[{rating:.0f}]{cat_tag} {title}')

    if n_items > max_items:
        lines.append(f"... and {n_items - max_items} more items")

    ratings = user_df["review_rating"].values
    avg = np.mean(ratings)
    std = np.std(ratings)

    if avg >= 4.0:
        style = "generous reviewer"
    elif avg <= 2.5:
        style = "critical reviewer"
    else:
        style = "balanced reviewer"

    dist = {int(r): 0 for r in range(1, 6)}
    for r in ratings:
        dist[int(r)] = dist.get(int(r), 0) + 1

    lines.append(f"\nRATING PATTERN: avg {avg:.1f}/5.0, {style} (std={std:.2f})")
    lines.append(f"Distribution: {dist}")

    return "\n".join(lines)


def build_grounded_prompts(
    parquet_path: str,
    user2idx: dict,
    category_label: str = "this category",
    n: int = 500,
    min_reviews: int = 10,
    seed: int = 42,
    show_per_item_category: bool = False,
) -> tuple[list[dict], dict]:
    df = pd.read_parquet(parquet_path)
    sampled_users, mapping = sample_grounded_users(parquet_path, user2idx, n, min_reviews, seed)

    system_msg = GROUNDED_SYSTEM_TEMPLATE.format(category_label=category_label)

    prompts = []
    for i, uid in enumerate(sampled_users):
        user_df = df[df["user_id"] == uid]
        profile = build_behavioral_profile(
            user_df,
            category_label=category_label,
            show_per_item_category=show_per_item_category,
        )

        persona_id = f"grounded_{i:04d}"
        user_msg = GROUNDED_USER_TEMPLATE.format(
            behavioral_profile=profile,
            category_label=category_label,
        )

        prompts.append({
            "persona_id": persona_id,
            "strategy": "grounded",
            "params": {"real_user_id": uid, "n_reviews": len(user_df)},
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        })

    return prompts, mapping


def save_grounded_mapping(mapping: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(mapping, f, indent=2)
    print(f"Saved grounded mapping ({len(mapping)} entries) -> {path}")
