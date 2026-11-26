"""Parsing of MVSA-Single ``labelResultAll.txt``.

File format (tab-separated, header row ``ID<TAB>text,image``)::

    ID      text,image
    1       neutral,positive
    2       neutral,positive
    ...

Each row carries TWO separate annotations: the sentiment of the tweet TEXT
and the sentiment of the attached IMAGE. There is NO official joint label.
This module only parses; target-label construction lives in ``labels.py``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

VALID_LABELS = {"negative", "neutral", "positive"}
_ID_RE = re.compile(r"^\d+$")


@dataclass
class LabelRow:
    sample_id: int
    text_label: str
    image_label: str


def parse_label_file(path: str | Path) -> pd.DataFrame:
    """Parse labelResultAll.txt into a DataFrame with columns
    ``sample_id, text_label, image_label``.

    Raises ValueError on malformed rows rather than silently skipping them.
    """
    path = Path(path)
    rows: list[dict] = []
    errors: list[str] = []

    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.strip():
            raise ValueError(f"Empty label file: {path}")
        for lineno, line in enumerate(f, start=2):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                errors.append(f"line {lineno}: expected >=2 tab fields, got {len(parts)}")
                continue
            sid_raw, label_cell = parts[0].strip(), parts[1].strip()
            if not _ID_RE.match(sid_raw):
                errors.append(f"line {lineno}: non-numeric ID {sid_raw!r}")
                continue
            lab_parts = [p.strip() for p in label_cell.split(",")]
            if len(lab_parts) != 2:
                errors.append(f"line {lineno}: label cell {label_cell!r} does not contain exactly 2 labels")
                continue
            text_label, image_label = lab_parts
            if text_label not in VALID_LABELS or image_label not in VALID_LABELS:
                errors.append(
                    f"line {lineno}: invalid labels text={text_label!r} image={image_label!r}"
                )
                continue
            rows.append(
                {
                    "sample_id": int(sid_raw),
                    "text_label": text_label,
                    "image_label": image_label,
                }
            )

    if errors:
        raise ValueError(
            f"{len(errors)} malformed label row(s) in {path}:\n" + "\n".join(errors[:20])
        )
    if not rows:
        raise ValueError(f"No valid label rows parsed from {path}")

    df = pd.DataFrame(rows)
    dupes = df["sample_id"].duplicated()
    if dupes.any():
        raise ValueError(f"Duplicate sample IDs in {path}: {df.loc[dupes, 'sample_id'].tolist()[:20]}")
    return df.sort_values("sample_id").reset_index(drop=True)


def label_combinations(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulation of (text_label x image_label) with counts."""
    return (
        df.groupby(["text_label", "image_label"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=sorted(VALID_LABELS), columns=sorted(VALID_LABELS), fill_value=0)
    )
