"""Loss helpers."""
from __future__ import annotations

import torch
import torch.nn as nn


def class_weights_from_targets(targets, num_classes: int,
                               device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights (sklearn-style 'balanced')."""
    counts = torch.bincount(torch.as_tensor(targets, dtype=torch.long),
                            minlength=num_classes).float()
    weights = counts.sum() / (num_classes * counts.clamp(min=1.0))
    return weights.to(device)


def build_criterion(cfg: dict, targets, num_classes: int,
                    device: torch.device) -> nn.Module:
    if cfg["training"].get("use_class_weights", False):
        w = class_weights_from_targets(targets, num_classes, device)
        return nn.CrossEntropyLoss(weight=w)
    return nn.CrossEntropyLoss()
