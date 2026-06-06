"""
PyTorch Lightning training module for UserForge preference learning.
Adapted from PAL (ICLR 2025) lightningmodule.py.
"""
import pytorch_lightning as pl
import torch
import torch.optim as optim

from .pref_learner import PrefLearnerAmazon
from .losses import get_loss_fn


class UserForgeTrainer(pl.LightningModule):

    def __init__(
        self,
        n_users: int,
        # Model params
        k: int = 8,
        d_input: int = 384,
        d_pref: int = 128,
        proj_hidden: int = 256,
        proj_layers: int = 2,
        dropout: float = 0.0,
        score_type: str = "angle",
        sfx_temperature: float = 1.0,
        # Loss params
        loss_type: str = "ce",
        loss_margin: float = 1.0,
        loss_gamma: float = 5.0,
        # Optimizer params
        lr_proj: float = 1e-4,
        lr_w: float = 5e-3,
        lr_logit_scale: float = 0.1,
        wd_proj: float = 0.01,
        wd_w: float = 0.0,
        # Training params
        warmup_ratio: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = PrefLearnerAmazon(
            n_users=n_users, k=k, d_input=d_input, d_pref=d_pref,
            proj_hidden=proj_hidden, proj_layers=proj_layers,
            dropout=dropout, score_type=score_type,
            sfx_temperature=sfx_temperature,
        )
        self.loss_fn = get_loss_fn(
            loss_type, margin=loss_margin, gamma=loss_gamma,
        )
        self.score_type = score_type

    def _step(self, batch):
        user_idx = batch["user_idx"]
        context_emb = batch["context_emb"]
        item_a_emb = batch["item_a_emb"]
        item_b_emb = batch["item_b_emb"]

        score_a, score_b = self.model(user_idx, context_emb, item_a_emb, item_b_emb)
        loss = self.loss_fn(score_a, score_b)
        acc = (score_a > score_b).float().mean()
        return loss, acc

    def training_step(self, batch, batch_idx):
        loss, acc = self._step(batch)
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, acc = self._step(batch)
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/acc", acc, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        loss, acc = self._step(batch)
        self.log("test/loss", loss)
        self.log("test/acc", acc)
        return loss

    def configure_optimizers(self):
        hp = self.hparams
        param_groups = [
            {
                "params": (
                    list(self.model.user_learner.projectors.parameters())
                    + list(self.model.item_learner.projector.parameters())
                ),
                "lr": hp.lr_proj,
                "weight_decay": hp.wd_proj,
            },
            {
                "params": [self.model.user_learner.user_weights.weight],
                "lr": hp.lr_w,
                "weight_decay": hp.wd_w,
            },
        ]
        if self.score_type in ("angle",):
            param_groups.append({
                "params": [self.model.logit_scale],
                "lr": hp.lr_logit_scale,
                "weight_decay": 0.0,
            })

        optimizer = optim.AdamW(param_groups)

        total_steps = self.trainer.estimated_stepping_batches
        max_lrs = [hp.lr_proj, hp.lr_w]
        if self.score_type in ("angle",):
            max_lrs.append(hp.lr_logit_scale)

        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs,
            total_steps=total_steps,
            pct_start=hp.warmup_ratio,
            anneal_strategy="cos",
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
