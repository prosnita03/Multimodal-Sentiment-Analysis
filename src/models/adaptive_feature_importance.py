"""Missing-Modality-Aware Adaptive Feature Importance (AFI) module.

Given the concatenated feature vector F = [F_img ; F_txt] and a binary
availability mask m = [m_img, m_txt] in {0,1}^2, the module learns a
feature-wise importance gate:

    G     = MLP_gate([F ; m])            # Linear -> ReLU -> Dropout -> Linear
    A     = sigmoid(G)                    # per-feature importance in (0,1)
    F_adp = A ⊙ F                         # gated fused representation

The mask is concatenated (not broadcast) so the gate can learn distinct
behaviour for the three conditions: both present, image missing, text
missing. When a modality is missing its feature block is already a zero
vector; the mask additionally tells the gate *why* it is zero, which a zero
vector alone cannot express (a real feature could in principle be near-zero).

Dimensions (defaults): F is (B, img_dim + txt_dim); m is (B, 2);
G is (B, img_dim + txt_dim); A ⊙ F keeps (B, img_dim + txt_dim).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AdaptiveFeatureImportance(nn.Module):
    def __init__(self, fused_dim: int, hidden_dim: int = 256,
                 dropout: float = 0.3):
        super().__init__()
        self.fused_dim = fused_dim
        self.gate = nn.Sequential(
            nn.Linear(fused_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fused_dim),
        )

    def forward(self, fused: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (F_adaptive, importance_weights A)."""
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        gate_in = torch.cat([fused, mask], dim=1)
        A = torch.sigmoid(self.gate(gate_in))
        return A * fused, A
