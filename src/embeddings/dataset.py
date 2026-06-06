"""
Dataset and DataModule for pairwise preference learning.

Loads precomputed .npy embeddings (memory-mapped) and pairwise preference
parquets. Converts to integer-indexed tensors for fast batching.
"""
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pathlib import Path


class PairwisePreferenceDataset(Dataset):
    """
    Each sample: (user_idx, context_emb, item_a_emb, item_b_emb)
    item_a is always the preferred item (canonicalized pairs).
    """

    def __init__(
        self,
        pairs_path: str,
        review_embs_path: str,
        item_embs_path: str,
    ):
        pairs_df = pd.read_parquet(pairs_path)
        self.user_idx = pairs_df["user_idx"].values.astype(np.int64)
        self.ctx_row = pairs_df["ctx_row"].values.astype(np.int64)
        self.item_a_idx = pairs_df["item_a_idx"].values.astype(np.int64)
        self.item_b_idx = pairs_df["item_b_idx"].values.astype(np.int64)
        self.n_pairs = len(pairs_df)

        # Memory-map embeddings for efficient random access
        self.review_embs = np.load(review_embs_path, mmap_mode="r")
        self.item_embs = np.load(item_embs_path, mmap_mode="r")

    def __len__(self) -> int:
        return self.n_pairs

    def __getitem__(self, idx: int) -> dict:
        return {
            "user_idx": self.user_idx[idx],
            "context_emb": self.review_embs[self.ctx_row[idx]].copy(),
            "item_a_emb": self.item_embs[self.item_a_idx[idx]].copy(),
            "item_b_emb": self.item_embs[self.item_b_idx[idx]].copy(),
        }


class PreferenceDataModule(pl.LightningDataModule):

    def __init__(
        self,
        category: str,
        cache_dir: str = "data/embeddings",
        batch_size: int = 512,
        num_workers: int = 4,
    ):
        super().__init__()
        self.category = category
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers

        self._n_users = None

    @property
    def n_users(self) -> int:
        if self._n_users is None:
            path = self.cache_dir / f"{self.category}_user2idx.json"
            with open(path) as f:
                self._n_users = len(json.load(f))
        return self._n_users

    def setup(self, stage=None):
        base = self.cache_dir
        cat = self.category
        review_embs = str(base / f"{cat}_review_embs.npy")
        item_embs = str(base / f"{cat}_item_embs.npy")

        if stage == "fit" or stage is None:
            self.train_ds = PairwisePreferenceDataset(
                str(base / f"{cat}_pairs_train.parquet"),
                review_embs, item_embs,
            )
            self.val_ds = PairwisePreferenceDataset(
                str(base / f"{cat}_pairs_valid.parquet"),
                review_embs, item_embs,
            )

        if stage == "test" or stage is None:
            test_path = base / f"{cat}_pairs_test.parquet"
            if test_path.exists():
                self.test_ds = PairwisePreferenceDataset(
                    str(test_path), review_embs, item_embs,
                )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self):
        if hasattr(self, "test_ds"):
            return DataLoader(
                self.test_ds,
                batch_size=self.batch_size * 2,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
            )
        return None
