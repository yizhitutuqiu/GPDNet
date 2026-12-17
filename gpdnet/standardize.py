"""Online feature statistics for 30-frame MIA clips."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class OnlineStandardizeConfig:
    eps: float = 1e-6
    momentum: float = 0.01  # EMA update; smaller = slower changes
    clip_std_min: float = 1e-3


class OnlineStandardizer(nn.Module):
    """
    Standardize [batch, features] over the batch dimension only.
    Each time-channel pair has its own running mean and variance.
    """

    def __init__(self, dim: int, cfg: Optional[OnlineStandardizeConfig] = None):
        super().__init__()
        self.dim = int(dim)
        self.cfg = cfg or OnlineStandardizeConfig()

        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"Expected x shape (N,{self.dim}), got {tuple(x.shape)}")
        x = x.detach()
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)

        if not bool(self.initialized.item()):
            self.mean.copy_(batch_mean)
            self.var.copy_(torch.clamp_min(batch_var, self.cfg.clip_std_min**2))
            self.initialized.fill_(True)
            return

        m = float(self.cfg.momentum)
        self.mean.mul_(1.0 - m).add_(batch_mean, alpha=m)
        self.var.mul_(1.0 - m).add_(torch.clamp_min(batch_var, self.cfg.clip_std_min**2), alpha=m)

    def forward(self, x: torch.Tensor, *, update: bool) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"Expected x shape (N,{self.dim}), got {tuple(x.shape)}")
        if update:
            self.update(x)
        # Avoid amplifying nearly constant coordinates.
        var_safe_threshold = 1e-4
        safe_var = torch.where(
            self.var < var_safe_threshold,
            torch.ones_like(self.var, device=self.var.device, dtype=self.var.dtype),
            self.var,
        )
        std = torch.sqrt(safe_var + float(self.cfg.eps))
        return (x - self.mean) / std
