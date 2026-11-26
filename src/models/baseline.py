"""Baseline model: concat(image_feat, text_feat) -> MLP -> logits.

This is Model A. The same fused representation feeds Model B; the ONLY
difference is the AdaptiveFeatureImportance module inserted between
concatenation and the classifier.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BaselineModel(nn.Module):
    def __init__(self, img_dim: int, txt_dim: int, num_classes: int,
                 hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.img_dim = img_dim
        self.txt_dim = txt_dim
        fused_dim = img_dim + txt_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        # mask is accepted for interface compatibility; baseline ignores it
        fused = torch.cat([img_feat, txt_feat], dim=1)
        return self.classifier(fused)
