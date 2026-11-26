"""Deterministic stratified train/val/test split.

Splits are computed ONCE over the target labels produced by the configured
label strategy and saved to ``data/processed/splits_{strategy}.json`` so that
every model (baseline, proposed, ablations) uses the IDENTICAL partition —
no leakage, no per-model re-splitting.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(
    labels_df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
    out_path: str | Path | None = None,
) -> dict[str, list[int]]:
    """Two-stage stratified split: first carve off test, then split the rest
    into train/val. Guarantees disjoint, stratified partitions."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1")

    ids = labels_df["sample_id"].to_numpy()
    y = labels_df["target"].to_numpy()

    # Stage 1: hold out test
    idx_trainval, idx_test = train_test_split(
        np.arange(len(y)),
        test_size=test_frac,
        random_state=seed,
        stratify=y,
    )
    # Stage 2: split remainder into train/val, preserving the val fraction
    # relative to the FULL dataset
    val_rel = val_frac / (train_frac + val_frac)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_rel,
        random_state=seed,
        stratify=y[idx_trainval],
    )

    splits = {
        "train": sorted(int(ids[i]) for i in idx_train),
        "val": sorted(int(ids[i]) for i in idx_val),
        "test": sorted(int(ids[i]) for i in idx_test),
    }

    # Disjointness assertion
    all_ids = splits["train"] + splits["val"] + splits["test"]
    assert len(all_ids) == len(set(all_ids)) == len(y), "split produced overlap"

    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "fractions": [train_frac, val_frac, test_frac],
                       "splits": splits}, f, indent=2)
    return splits


def load_splits(path: str | Path) -> dict[str, list[int]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["splits"]


def split_stats(labels_df: pd.DataFrame, splits: dict[str, list[int]]) -> dict:
    id_to_target = dict(zip(labels_df["sample_id"], labels_df["target"]))
    stats = {}
    for name, ids in splits.items():
        targets = pd.Series([id_to_target[i] for i in ids])
        stats[name] = {
            "n": len(ids),
            "class_counts": targets.value_counts().sort_index().to_dict(),
        }
    return stats
