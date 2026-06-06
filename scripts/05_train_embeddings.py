"""
Train the UserForge preference embedding model.

Usage:
  python scripts/05_train_embeddings.py --config configs/default.yaml
  python scripts/05_train_embeddings.py --config configs/default.yaml \
    --category Arts_Crafts_and_Sewing --k 8 --d_pref 256 --gpu 1

Override any config value via CLI flags.
"""
import argparse
import json
import sys
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping, ModelCheckpoint, LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger
from omegaconf import OmegaConf

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.embeddings.dataset import PreferenceDataModule
from src.embeddings.lightning_module import UserForgeTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    # Allow any override
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--d_pref", type=int, default=None)
    parser.add_argument("--score_type", type=str, default=None)
    parser.add_argument("--loss_type", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--lr_proj", type=float, default=None)
    parser.add_argument("--lr_w", type=float, default=None)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    args = parser.parse_args()

    # Load config
    cfg = OmegaConf.load(args.config)

    # Apply CLI overrides
    if args.category is not None:
        cfg.data.category = args.category
    if args.k is not None:
        cfg.model.K = args.k
    if args.d_pref is not None:
        cfg.model.d_pref = args.d_pref
    if args.score_type is not None:
        cfg.model.score_type = args.score_type
    if args.loss_type is not None:
        cfg.training.loss_type = args.loss_type
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.max_epochs is not None:
        cfg.training.max_epochs = args.max_epochs
    if args.lr_proj is not None:
        cfg.training.lr_proj = args.lr_proj
    if args.lr_w is not None:
        cfg.training.lr_w = args.lr_w
    if args.gpu is not None:
        cfg.training.gpu = args.gpu
    if args.num_workers is not None:
        cfg.training.num_workers = args.num_workers
    if args.no_wandb:
        cfg.wandb.enabled = False

    print("=" * 60)
    print("UserForge Training")
    print("=" * 60)
    print(OmegaConf.to_yaml(cfg))

    # Seed
    pl.seed_everything(cfg.training.seed)

    # Auto-adjust batch_size for small datasets (avoids OneCycleLR total_steps=0 crash)
    pairs_path = Path(cfg.data.cache_dir) / f"{cfg.data.category}_pairs_train.parquet"
    if pairs_path.exists():
        import pandas as _pd
        n_train_pairs = len(_pd.read_parquet(pairs_path))
        auto_bs = min(cfg.training.batch_size, max(16, n_train_pairs // 4))
        if auto_bs != cfg.training.batch_size:
            print(f"[auto] batch_size {cfg.training.batch_size} → {auto_bs} ({n_train_pairs} train pairs)")
            cfg.training.batch_size = auto_bs

    # DataModule
    dm = PreferenceDataModule(
        category=cfg.data.category,
        cache_dir=cfg.data.cache_dir,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
    )
    dm.setup("fit")
    n_users = dm.n_users
    print(f"n_users = {n_users}")
    print(f"train pairs = {len(dm.train_ds)}")
    print(f"val pairs = {len(dm.val_ds)}")

    # Model
    model = UserForgeTrainer(
        n_users=n_users,
        k=cfg.model.K,
        d_input=cfg.model.d_text,
        d_pref=cfg.model.d_pref,
        proj_hidden=cfg.model.proj_hidden,
        proj_layers=cfg.model.proj_layers,
        dropout=cfg.model.dropout,
        score_type=cfg.model.score_type,
        sfx_temperature=cfg.model.sfx_temperature,
        loss_type=cfg.training.loss_type,
        loss_margin=cfg.training.loss_margin,
        loss_gamma=cfg.training.loss_gamma,
        lr_proj=cfg.training.lr_proj,
        lr_w=cfg.training.lr_w,
        lr_logit_scale=cfg.training.get("lr_logit_scale", 0.1),
        wd_proj=cfg.training.wd_proj,
        wd_w=cfg.training.wd_w,
        warmup_ratio=cfg.training.warmup_ratio,
    )

    # Callbacks
    ckpt_dir = Path("checkpoints") / cfg.data.category
    callbacks = [
        EarlyStopping(
            monitor="val/loss",
            mode="min",
            patience=cfg.training.patience,
            min_delta=0.001,
        ),
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            monitor="val/acc",
            mode="max",
            save_top_k=3,
            filename="userforge-{epoch:02d}-{val/acc:.4f}",
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # Logger
    logger = None
    if cfg.wandb.enabled:
        run_name = f"{cfg.data.category}_d{cfg.model.d_pref}_k{cfg.model.K}_{cfg.model.score_type}"
        logger = WandbLogger(
            project=cfg.wandb.project,
            name=run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        precision=cfg.training.precision,
        gradient_clip_val=cfg.training.gradient_clip_val,
        callbacks=callbacks,
        logger=logger,
        accelerator="gpu" if cfg.training.gpu >= 0 else "cpu",
        devices=[cfg.training.gpu] if cfg.training.gpu >= 0 else "auto",
        val_check_interval=0.25,
        log_every_n_steps=50,
        deterministic=True,
    )

    trainer.fit(model, datamodule=dm)

    # Test if test data exists
    dm.setup("test")
    if hasattr(dm, "test_ds"):
        trainer.test(model, datamodule=dm)

    print(f"\nBest model: {callbacks[1].best_model_path}")
    print(f"Best val/acc: {callbacks[1].best_model_score:.4f}")


if __name__ == "__main__":
    main()
