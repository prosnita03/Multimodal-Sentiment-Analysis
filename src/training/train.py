"""CLI entry point for training baseline and/or proposed model.

Usage:
    python -m src.training.train --model baseline
    python -m src.training.train --model proposed
    python -m src.training.train --model all

Pipeline: audit (if needed) -> label strategy -> splits -> cached features ->
train -> save checkpoint + history.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.data_audit import run_audit
from src.data.dataset import build_datasets
from src.data.label_parser import parse_label_file
from src.data.labels import apply_label_strategy
from src.data.splitting import load_splits, make_splits, split_stats
from src.models.baseline import BaselineModel
from src.models.proposed_model import ProposedModel
from src.training.trainer import train_model
from src.utils.config import get_path, load_config
from src.utils.device import describe_device, get_device
from src.utils.logging import get_logger, write_json
from src.utils.seed import set_seed

log = get_logger("train")


def prepare_data(cfg: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Return (labels_df, splits, feature_cache). Runs audit first if the
    processed label tables do not exist yet."""
    processed = get_path(cfg, "processed_dir")
    audit_json = processed / "audit_report.json"

    if not audit_json.exists():
        log.info("running dataset audit ...")
        run_audit(cfg)

    strategy = cfg["data"]["label_strategy"]
    labels_csv = processed / f"labels_{strategy}.csv"
    if not labels_csv.exists():
        # rebuild from usable_labels
        usable = pd.read_csv(processed / "usable_labels.csv", dtype={"sample_id": str})
        usable["sample_id"] = usable["sample_id"].astype(int)
        out = apply_label_strategy(usable, strategy, cfg["data"]["label_map"])
        out.to_csv(labels_csv, index=False)

    df = pd.read_csv(labels_csv)
    df["sample_id"] = df["sample_id"].astype(int)

    split_path = processed / f"splits_{strategy}.json"
    if split_path.exists():
        splits = load_splits(split_path)
    else:
        s = cfg["data"]["split"]
        splits = make_splits(
            df, s["train_frac"], s["val_frac"], s["test_frac"],
            int(cfg["project"]["seed"]), out_path=split_path,
        )
        stats = split_stats(df, splits)
        write_json(processed / f"split_stats_{strategy}.json", stats)
        log.info("split stats: %s", json.dumps(stats))

    return df, splits, {}


def build_model(name: str, cfg: dict, img_dim: int, txt_dim: int):
    mcfg = cfg["models"]
    nc = int(cfg["data"]["num_classes"])
    if name == "baseline":
        return BaselineModel(img_dim, txt_dim, nc, mcfg["hidden_dim"], mcfg["dropout"])
    if name == "proposed":
        return ProposedModel(img_dim, txt_dim, nc, mcfg["hidden_dim"], mcfg["dropout"],
                             use_mask=True)
    if name == "proposed_nomask":  # ablation: gate without availability info
        return ProposedModel(img_dim, txt_dim, nc, mcfg["hidden_dim"], mcfg["dropout"],
                             use_mask=False)
    raise ValueError(f"unknown model {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "proposed", "proposed_nomask", "all"],
                    default="all")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))
    device = get_device(cfg["project"].get("device", "auto"))
    log.info("device: %s", describe_device(device))
    log.info("label_strategy: %s", cfg["data"]["label_strategy"])

    df, splits, _ = prepare_data(cfg)
    datasets, features = build_datasets(cfg, df, splits)
    img_dim, txt_dim = features["img_dim"], features["txt_dim"]
    log.info("feature dims: img=%d txt=%d fused=%d", img_dim, txt_dim, img_dim + txt_dim)

    class_names = cfg["data"]["class_names"]
    targets_train = datasets["train"].targets
    ckpt_dir = get_path(cfg, "checkpoints_dir")
    hist_path = get_path(cfg, "logs_dir") / "training_history.jsonl"
    strategy = cfg["data"]["label_strategy"]

    names = ["baseline", "proposed"] if args.model == "all" else [args.model]
    for name in names:
        model = build_model(name, cfg, img_dim, txt_dim).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info("training %s (%d params)", name, n_params)
        result = train_model(
            model, datasets, cfg, run_name=f"{strategy}_{name}",
            device=device, class_names=class_names,
            targets_train=targets_train, checkpoint_dir=ckpt_dir,
            history_path=hist_path,
        )
        write_json(
            get_path(cfg, "metrics_dir") / f"train_summary_{strategy}_{name}.json",
            {"run": f"{strategy}_{name}", "best_val_macro_f1": result["best_val_macro_f1"],
             "checkpoint": result["checkpoint"], "n_params": n_params},
        )
        log.info("%s done. best val macro-F1=%.4f", name, result["best_val_macro_f1"])


if __name__ == "__main__":
    main()
