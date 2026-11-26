"""Image preprocessing for the frozen torchvision encoder."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def build_image_transform(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet-normalized eval/train transform (resize+crop)."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def load_image_tensor(path: str | Path, image_size: int = 224) -> torch.Tensor:
    """Load a single image and return a (3, H, W) float tensor."""
    img = Image.open(path).convert("RGB")
    return build_image_transform(image_size)(img)
