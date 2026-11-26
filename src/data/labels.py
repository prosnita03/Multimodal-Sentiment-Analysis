"""Target-label construction strategies.

IMPORTANT: MVSA-Single provides separate TEXT and IMAGE annotations and NO
official joint label. The strategies below are documented, literature-grounded
choices — not ground truth. The active strategy is selected via
``config.yaml -> data.label_strategy`` and the resulting mapping is saved with
every run for reproducibility.

Strategies
----------
consistent : keep only samples where text_label == image_label. The shared
             label becomes the target. (~2592 samples on MVSA-Single.)
             Rationale: the only unambiguous joint-sentiment signal in the
             annotations; used by recent protocol-aware work.

xu_mao     : Xu & Mao (2017) pooled-label rule, the de-facto standard in the
             MVSA literature (e.g. arXiv:2106.08829):
               - text_label == image_label            -> that label
               - one is neutral, other is polar       -> the polar label
               - positive <-> negative (conflict)     -> sample dropped
             (~4511 samples on MVSA-Single.)

text       : target = text_label for every sample. Maximum data; the image
             annotation is then only used for diagnostics. Weakest claim for
             a *multimodal* target — retained for ablation/comparison.
"""
from __future__ import annotations

import pandas as pd

POLAR = {"positive", "negative"}


def apply_label_strategy(
    df: pd.DataFrame, strategy: str, label_map: dict[str, int]
) -> pd.DataFrame:
    """Return a DataFrame with columns
    ``sample_id, text_label, image_label, target_label``.

    Samples dropped by the strategy are excluded (their IDs are recoverable
    by diffing against the input frame).
    """
    df = df.copy()
    df["target_label"] = ""

    if strategy == "consistent":
        mask = df["text_label"] == df["image_label"]
        df.loc[mask, "target_label"] = df.loc[mask, "text_label"]
    elif strategy == "xu_mao":
        same = df["text_label"] == df["image_label"]
        df.loc[same, "target_label"] = df.loc[same, "text_label"]

        # one neutral, one polar -> polar label
        t_neutral = df["text_label"] == "neutral"
        i_neutral = df["image_label"] == "neutral"
        polar_from_text = ~t_neutral & i_neutral
        polar_from_image = t_neutral & ~i_neutral
        df.loc[polar_from_text, "target_label"] = df.loc[polar_from_text, "text_label"]
        df.loc[polar_from_image, "target_label"] = df.loc[polar_from_image, "image_label"]
        # remaining rows are pos<->neg conflicts -> stay "" (dropped)
    elif strategy == "text":
        df["target_label"] = df["text_label"]
    else:
        raise ValueError(f"Unknown label_strategy: {strategy!r}")

    out = df[df["target_label"] != ""].reset_index(drop=True)
    out["target"] = out["target_label"].map(label_map)
    if out["target"].isna().any():
        raise ValueError("Label map missing entries for produced target labels")
    out["target"] = out["target"].astype(int)
    return out[["sample_id", "text_label", "image_label", "target_label", "target"]]


def describe_strategy(df_in: pd.DataFrame, df_out: pd.DataFrame, strategy: str) -> dict:
    """Summary dict used in audit/report outputs."""
    kept_ids = set(df_out["sample_id"])
    dropped = df_in[~df_in["sample_id"].isin(kept_ids)]
    return {
        "strategy": strategy,
        "input_samples": int(len(df_in)),
        "kept_samples": int(len(df_out)),
        "dropped_samples": int(len(dropped)),
        "target_distribution": df_out["target_label"].value_counts().to_dict(),
    }
