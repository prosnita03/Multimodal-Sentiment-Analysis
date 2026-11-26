"""Device selection helpers."""
from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Return the torch device indicated by config (`auto` -> cuda if present)."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return "cpu"
