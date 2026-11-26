"""Image encoder wrapper.

Default: torchvision ResNet-18, ImageNet-pretrained, frozen. The final
classification layer is replaced by Identity so the output is the 512-d
avg-pooled feature vector used for fusion.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_image_encoder(cfg: dict, device: torch.device | None = None):
    """Return (encoder_module, feature_dim)."""
    name = cfg.get("name", "resnet18")
    weights_name = cfg.get("weights", "IMAGENET1K_V1")

    weights_enum_name = {
        "resnet18": "ResNet18_Weights",
        "resnet50": "ResNet50_Weights",
        "mobilenet_v3_large": "MobileNet_V3_Large_Weights",
    }.get(name)
    if weights_enum_name is None:
        raise ValueError(f"Unsupported image encoder: {name}")
    weights_cls = getattr(models, weights_enum_name, None)
    weights_enum = getattr(weights_cls, weights_name, None) if weights_cls else None
    if weights_enum is None:
        raise ValueError(f"Unknown weights {weights_name} for {name}")

    if name == "resnet18":
        net = models.resnet18(weights=weights_enum)
        feat_dim = net.fc.in_features  # 512
        net.fc = nn.Identity()
    elif name == "resnet50":
        net = models.resnet50(weights=weights_enum)
        feat_dim = net.fc.in_features  # 2048
        net.fc = nn.Identity()
    elif name == "mobilenet_v3_large":
        net = models.mobilenet_v3_large(weights=weights_enum)
        feat_dim = net.classifier[3].in_features
        net.classifier = nn.Identity()
    else:
        raise ValueError(f"Unsupported image encoder: {name}")

    if not cfg.get("pretrained", True):
        # rebuild without weights if requested
        if name == "resnet18":
            net = models.resnet18(weights=None)
            net.fc = nn.Identity()
        elif name == "resnet50":
            net = models.resnet50(weights=None)
            net.fc = nn.Identity()
        else:
            raise ValueError("pretrained=false only implemented for resnet*")

    if device is not None:
        net = net.to(device)

    if not cfg.get("finetune", False):
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()

    return net, feat_dim
