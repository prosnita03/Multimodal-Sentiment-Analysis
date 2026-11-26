"""Dataset audit: file pairing, integrity checks, label statistics.

Produces ``data/processed/audit_report.json`` and ``audit_tables.csv`` and is
fully independent of model training — run ``python -m src.data.data_audit``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.label_parser import label_combinations, parse_label_file
from src.data.labels import apply_label_strategy, describe_strategy


def _safe_read_image(path: Path) -> tuple[bool, str]:
    try:
        with Image.open(path) as im:
            im.verify()
        return True, ""
    except Exception as e:  # noqa: BLE001 - audit must record, not crash
        return False, str(e)


def _read_text(path: Path) -> tuple[bool, str, bool]:
    """Read a tweet text file. Returns (ok, content, had_encoding_issue).

    Raw Twitter scrapes contain non-UTF-8 bytes (latin-1 chars, stray
    control bytes). We decode as UTF-8 with replacement rather than
    discarding the sample; ``had_encoding_issue`` flags files where
    replacement occurred so the count is reported in the audit.
    """
    try:
        raw = path.read_bytes()
    except Exception as e:  # noqa: BLE001
        return False, "", False
    try:
        content = raw.decode("utf-8")
        return True, content, False
    except UnicodeDecodeError:
        content = raw.decode("utf-8", errors="replace")
        return True, content, True


def run_audit(cfg: dict) -> dict:
    raw_dir = Path(cfg["paths"]["raw_data_dir"])
    data_dir = raw_dir / "data"
    label_rel = Path(cfg["paths"]["label_file"])
    # config absolutizes paths against the project root; the label file lives
    # inside raw_data_dir, so prefer raw_dir/<name> when it exists there.
    candidate = raw_dir / label_rel.name
    label_path = candidate if candidate.exists() else (
        label_rel if label_rel.is_absolute() else raw_dir / label_rel
    )
    processed = Path(cfg["paths"]["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)

    labels = parse_label_file(label_path)

    jpg_files = {p.stem: p for p in data_dir.glob(f"*{cfg['data']['image_ext']}")}
    txt_files = {p.stem: p for p in data_dir.glob(f"*{cfg['data']['text_ext']}")}

    label_ids = {str(s) for s in labels["sample_id"]}
    jpg_ids = set(jpg_files)
    txt_ids = set(txt_files)

    # Type-check IDs: stems must be numeric
    non_numeric = sorted(i for i in jpg_ids | txt_ids if not i.isdigit())

    matched_ids = sorted(label_ids & jpg_ids & txt_ids, key=int)
    missing_image = sorted(label_ids - jpg_ids, key=int)
    missing_text = sorted(label_ids - txt_ids, key=int)
    orphan_image = sorted(jpg_ids - label_ids, key=int)
    orphan_text = sorted(txt_ids - label_ids, key=int)

    # Integrity pass over matched files
    corrupt_images: dict[str, str] = {}
    unreadable_texts: dict[str, str] = {}
    non_utf8_texts: list[str] = []
    empty_texts: list[str] = []
    image_sizes: list[tuple[int, int]] = []

    for sid in matched_ids:
        ok, err = _safe_read_image(jpg_files[sid])
        if not ok:
            corrupt_images[sid] = err
            continue
        try:
            with Image.open(jpg_files[sid]) as im:
                image_sizes.append(im.size)
        except Exception:
            pass
        ok, content, had_enc_issue = _read_text(txt_files[sid])
        if not ok:
            unreadable_texts[sid] = "file read failed"
        else:
            if had_enc_issue:
                non_utf8_texts.append(sid)
            if not content.strip():
                empty_texts.append(sid)

    usable_ids = sorted(
        set(matched_ids) - set(corrupt_images) - set(unreadable_texts),
        key=int,
    )

    # Restrict labels to usable samples
    usable_labels = labels[labels["sample_id"].isin({int(i) for i in usable_ids})].copy()
    usable_labels["sample_id"] = usable_labels["sample_id"].astype(str)

    combos = label_combinations(usable_labels)

    # Apply every supported label strategy for the report (training uses one)
    strategy_reports = {}
    strategy_frames = {}
    label_map = cfg["data"]["label_map"]
    for strategy in ("consistent", "xu_mao", "text"):
        out = apply_label_strategy(usable_labels, strategy, label_map)
        strategy_frames[strategy] = out
        strategy_reports[strategy] = describe_strategy(usable_labels, out, strategy)

    agreement = float((usable_labels["text_label"] == usable_labels["image_label"]).mean())

    report = {
        "raw_data_dir": str(raw_dir),
        "total_label_rows": int(len(labels)),
        "image_files": len(jpg_files),
        "text_files": len(txt_files),
        "matched_pairs": len(matched_ids),
        "usable_pairs": len(usable_ids),
        "missing_image_count": len(missing_image),
        "missing_text_count": len(missing_text),
        "orphan_image_count": len(orphan_image),
        "orphan_text_count": len(orphan_text),
        "non_numeric_ids": non_numeric,
        "corrupt_image_count": len(corrupt_images),
        "unreadable_text_count": len(unreadable_texts),
        "non_utf8_text_count": len(non_utf8_texts),
        "empty_text_count": len(empty_texts),
        "duplicate_label_ids": int(labels["sample_id"].duplicated().sum()),
        "text_label_distribution": usable_labels["text_label"].value_counts().to_dict(),
        "image_label_distribution": usable_labels["image_label"].value_counts().to_dict(),
        "label_agreement_rate": agreement,
        "label_disagreement_rate": 1.0 - agreement,
        "label_combinations": {
            f"{t}|{i}": int(combos.loc[t, i])
            for t in combos.index
            for i in combos.columns
        },
        "label_strategies": strategy_reports,
        "corrupt_images": corrupt_images,
        "unreadable_texts": unreadable_texts,
        "non_utf8_text_ids": non_utf8_texts,
        "empty_text_ids": empty_texts,
        "missing_image_ids": missing_image,
        "missing_text_ids": missing_text,
    }

    out_json = processed / "audit_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save per-strategy label tables + full usable label table
    usable_labels.to_csv(processed / "usable_labels.csv", index=False)
    for name, frame in strategy_frames.items():
        frame.to_csv(processed / f"labels_{name}.csv", index=False)

    combos.to_csv(processed / "label_combinations.csv")

    # Image size stats for preprocessing sanity
    if image_sizes:
        arr = np.array(image_sizes)
        report["image_size_stats"] = {
            "min_width": int(arr[:, 0].min()),
            "max_width": int(arr[:, 0].max()),
            "min_height": int(arr[:, 1].min()),
            "max_height": int(arr[:, 1].max()),
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    from src.utils.config import load_config
    from src.utils.logging import get_logger

    log = get_logger("audit")
    cfg = load_config()
    rep = run_audit(cfg)
    log.info("Audit complete -> %s", Path(cfg["paths"]["processed_dir"]) / "audit_report.json")
    log.info("usable pairs: %d / %d", rep["usable_pairs"], rep["total_label_rows"])
    for name, s in rep["label_strategies"].items():
        log.info("strategy %-10s kept=%d dist=%s", name, s["kept_samples"], s["target_distribution"])
