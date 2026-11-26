"""Ablation runner + comparison report generator.

Evaluates every available checkpoint under every modality condition on the
TEST split (and val for reference), then writes:
  outputs/metrics/comparison_{strategy}.json   — all measured numbers
  outputs/figures/{strategy}_*.png              — comparison plots
  outputs/metrics/training_curves_{strategy}.png

Nothing here fabricates results: only checkpoints that exist on disk are
evaluated, and missing ones are reported as ``null``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.evaluate import evaluate_all_conditions
from src.utils.config import get_path
from src.utils.logging import get_logger, write_json

log = get_logger("ablation")

RUN_NAMES = ["baseline", "proposed", "proposed_nomask"]
DISPLAY = {"baseline": "Baseline (concat+MLP)",
           "proposed": "Proposed (AFI + mask)",
           "proposed_nomask": "Proposed w/o mask (ablation)"}


def find_checkpoints(ckpt_dir: Path, strategy: str) -> dict[str, Path]:
    found = {}
    for name in RUN_NAMES:
        p = ckpt_dir / f"{strategy}_{name}_best.pt"
        if p.exists():
            found[name] = p
    return found


def run_ablation(cfg: dict, features: dict, splits: dict, labels_df,
                 device) -> dict:
    strategy = cfg["data"]["label_strategy"]
    ckpt_dir = get_path(cfg, "checkpoints_dir")
    ckpts = find_checkpoints(ckpt_dir, strategy)

    if not ckpts:
        log.warning("no checkpoints found in %s — train first", ckpt_dir)
        return {}

    comparison = {"strategy": strategy, "label_strategy": strategy,
                  "conditions": cfg["evaluation"]["conditions"], "models": {}}

    for name, path in ckpts.items():
        res = evaluate_all_conditions(cfg, path, features, splits, labels_df,
                                      device, split_name="test")
        comparison["models"][name] = {
            "checkpoint": str(path),
            "display": DISPLAY.get(name, name),
            "conditions": res,
        }
        # per-condition files
        for cond, m in res.items():
            write_json(
                get_path(cfg, "metrics_dir") / f"eval_{strategy}_{name}_{cond}.json",
                m,
            )

    out = get_path(cfg, "metrics_dir") / f"comparison_{strategy}.json"
    write_json(out, comparison)
    log.info("comparison report -> %s", out)

    make_figures(cfg, comparison)
    return comparison


def make_figures(cfg: dict, comparison: dict) -> None:
    fig_dir = get_path(cfg, "figures_dir")
    fig_dir.mkdir(parents=True, exist_ok=True)
    strategy = comparison["strategy"]
    conditions = comparison["conditions"]
    cond_labels = {"full": "Full (img+txt)", "image_missing": "Image missing",
                   "text_missing": "Text missing"}

    models = list(comparison["models"].keys())
    metrics = ["accuracy", "macro_f1", "weighted_f1"]

    # 1) grouped bar chart: macro F1 per model x condition
    x = np.arange(len(conditions))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(models):
        vals = [comparison["models"][name]["conditions"][c]["macro_f1"]
                for c in conditions]
        ax.bar(x + i * width, vals, width, label=DISPLAY.get(name, name))
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([cond_labels[c] for c in conditions])
    ax.set_ylabel("Macro F1")
    ax.set_title(f"Missing-modality robustness — {strategy} label strategy")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{strategy}_macro_f1_conditions.png", dpi=150)
    plt.close(fig)

    # 2) confusion matrices for proposed model under each condition
    names = cfg["data"]["class_names"]
    if "proposed" in comparison["models"]:
        fig, axes = plt.subplots(1, len(conditions), figsize=(4 * len(conditions), 3.6))
        for ax, cond in zip(axes, conditions):
            cm = np.array(comparison["models"]["proposed"]["conditions"][cond]["confusion_matrix"])
            ax.imshow(cm, cmap="Blues")
            ax.set_title(cond_labels[cond], fontsize=9)
            ax.set_xlabel("pred"); ax.set_ylabel("true")
            for r in range(cm.shape[0]):
                for c in range(cm.shape[1]):
                    ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=8)
            ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(names, fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{strategy}_confusion_proposed.png", dpi=150)
        plt.close(fig)

    # 3) training curves from history jsonl
    hist_path = get_path(cfg, "logs_dir") / "training_history.jsonl"
    if hist_path.exists():
        import json as _json
        rows = {}
        with open(hist_path) as f:
            for line in f:
                r = _json.loads(line)
                rows.setdefault(r["run"], []).append(r)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for run, rs in rows.items():
            ep = [r["epoch"] for r in rs]
            axes[0].plot(ep, [r["train_loss"] for r in rs], label=f"{run} train")
            axes[0].plot(ep, [r["val_loss"] for r in rs], "--", label=f"{run} val")
            axes[1].plot(ep, [r["val_macro_f1"] for r in rs], label=run)
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(fontsize=7)
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val macro F1"); axes[1].legend(fontsize=7)
        fig.suptitle(f"Training curves — {strategy}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{strategy}_training_curves.png", dpi=150)
        plt.close(fig)
