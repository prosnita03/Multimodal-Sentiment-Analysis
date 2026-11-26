"""Proposed model (Model B).

concat(F_img, F_txt) -> AdaptiveFeatureImportance(F, mask) -> MLP -> logits

The mask MUST be supplied; a missing modality is represented upstream by a
zero feature vector, and the mask records which modalities are actually
present.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.adaptive_feature_importance import AdaptiveFeatureImportance


class ProposedModel(nn.Module):
    def __init__(self, img_dim: int, txt_dim: int, num_classes: int,
                 hidden_dim: int = 256, dropout: float = 0.3,
                 use_mask: bool = True):
        super().__init__()
        self.img_dim = img_dim
        self.txt_dim = txt_dim
        self.use_mask = use_mask
        fused_dim = img_dim + txt_dim
        self.afi = AdaptiveFeatureImportance(fused_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, img_feat: torch.Tensor, txt_feat: torch.Tensor,
                mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused = torch.cat([img_feat, txt_feat], dim=1)
        if self.use_mask:
            fused_adp, A = self.afi(fused, mask)
        else:
            # ablation: adaptive gate WITHOUT availability information —
            # feed an all-ones mask so the gate cannot see missingness
            ones = torch.ones_like(mask)
            fused_adp, A = self.afi(fused, ones)
        return self.classifier(fused_adp), A
