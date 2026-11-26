"""Evaluation of trained checkpoints under all modality conditions.

For each (model, condition) pair we build a FeatureDataset with
``force_condition`` set, run inference, and compute metrics. Results are
written to ``outputs/metrics/eval_{run}_{condition}.json`` and a combined
``comparison_{strategy}.json`` is produced by ``ablation.py``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import FeatureDataset, collate
from src.evaluation.metrics import compute_metrics
from src.models.baseline import BaselineModel
from src.models.proposed_model import ProposedModel
from src.utils.logging import get_logger

log = get_logger("evaluate")


def load_checkpoint(path: str | Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    use_mask = ckpt.get("use_mask")
    if use_mask is None:
        model = BaselineModel(
            ckpt["img_dim"], ckpt["txt_dim"], ckpt["num_classes"],
            ckpt.get("hidden_dim", 256), ckpt.get("dropout", 0.3),
        )
    else:
        model = ProposedModel(
            ckpt["img_dim"], ckpt["txt_dim"], ckpt["num_classes"],
            ckpt.get("hidden_dim", 256), ckpt.get("dropout", 0.3),
            use_mask=bool(use_mask),
        )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_dataset(model, dataset: FeatureDataset, device: torch.device,
                    batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate)
    all_probs = []
    for img, txt, mask, _ in loader:
        img, txt, mask = img.to(device), txt.to(device), mask.to(device)
        out = model(img, txt, mask)
        logits = out[0] if isinstance(out, tuple) else out
        all_probs.append(torch.softmax(logits, dim=1).cpu())
    probs = torch.cat(all_probs).numpy()
    return probs.argmax(1), probs


def evaluate_checkpoint(cfg: dict, checkpoint_path: str | Path,
                        features: dict, splits: dict[str, list[int]],
                        labels_df, condition: str, split_name: str = "test",
                        device: torch.device | None = None) -> dict:
    device = device or torch.device("cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device)

    ids = splits[split_name]
    id_to_target = dict(zip(labels_df["sample_id"], labels_df["target"]))
    targets = np.array([id_to_target[i] for i in ids])

    ds = FeatureDataset(
        ids, targets, features, cfg["missing_modality"],
        training=False, force_condition=condition,
    )
    preds, probs = predict_dataset(model, ds, device)
    metrics = compute_metrics(
        targets, preds, probs, class_names=cfg["data"]["class_names"]
    )
    metrics["run"] = ckpt.get("run_name")
    metrics["condition"] = condition
    metrics["split"] = split_name
    metrics["n_samples"] = len(ids)
    return metrics


def evaluate_all_conditions(cfg: dict, checkpoint_path: str | Path,
                            features: dict, splits: dict[str, list[int]],
                            labels_df, device: torch.device,
                            split_name: str = "test") -> dict[str, dict]:
    results = {}
    for cond in cfg["evaluation"]["conditions"]:
        results[cond] = evaluate_checkpoint(
            cfg, checkpoint_path, features, splits, labels_df,
            condition=cond, split_name=split_name, device=device,
        )
        log.info("%s | %s | acc=%.4f macroF1=%.4f",
                 Path(checkpoint_path).stem, cond,
                 results[cond]["accuracy"], results[cond]["macro_f1"])
    return results
