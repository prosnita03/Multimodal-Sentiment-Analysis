"""Training loop for feature-based models.

Works for both BaselineModel and ProposedModel: the trainer calls
``model(img, txt, mask)``; BaselineModel ignores the mask. For ProposedModel
the forward returns ``(logits, importance_weights)`` — the trainer detects a
tuple return and unpacks it.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_metrics
from src.utils.logging import append_jsonl, get_logger

log = get_logger("trainer")


def _forward(model, batch, device):
    img, txt, mask, y = batch
    img, txt, mask, y = img.to(device), txt.to(device), mask.to(device), y.to(device)
    out = model(img, txt, mask)
    if isinstance(out, tuple):
        logits, aux = out
        return logits, y, aux
    return out, y, None


def train_one_epoch(model, loader, criterion, optimizer, device,
                    grad_clip: float = 1.0) -> dict:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        logits, y, _ = _forward(model, batch, device)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return {"loss": total_loss / n, "acc": correct / n}


@torch.no_grad()
def evaluate(model, loader, criterion, device,
             class_names: list[str]) -> dict:
    model.eval()
    all_logits, all_y = [], []
    total_loss, n = 0.0, 0
    for batch in loader:
        logits, y, _ = _forward(model, batch, device)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        all_logits.append(logits.cpu())
        all_y.append(y.cpu())
        n += y.size(0)
    logits = torch.cat(all_logits)
    y = torch.cat(all_y)
    probs = torch.softmax(logits, dim=1).numpy()
    preds = logits.argmax(1).numpy()
    metrics = compute_metrics(y.numpy(), preds, probs, class_names)
    metrics["loss"] = total_loss / n
    return metrics


def train_model(
    model: torch.nn.Module,
    datasets: dict,
    cfg: dict,
    run_name: str,
    device: torch.device,
    class_names: list[str],
    targets_train,
    checkpoint_dir: str | Path,
    history_path: str | Path | None = None,
) -> dict:
    """Full training run with early stopping on val macro-F1.

    Returns the best validation metrics dict and saves
    ``checkpoints/{run_name}_best.pt`` containing model state + config info.
    """
    tcfg = cfg["training"]
    mcfg = cfg["models"]

    train_loader = DataLoader(datasets["train"], shuffle=True,
                              batch_size=int(tcfg["batch_size"]),
                              num_workers=int(tcfg.get("num_workers", 0)),
                              collate_fn=_collate)
    val_loader = DataLoader(datasets["val"], shuffle=False,
                            batch_size=int(tcfg["batch_size"]),
                            num_workers=int(tcfg.get("num_workers", 0)),
                            collate_fn=_collate)

    criterion = _build_criterion(cfg, targets_train, model, device)

    opt_name = tcfg.get("optimizer", "adamw")
    params = [p for p in model.parameters() if p.requires_grad]
    if opt_name == "adamw":
        opt = torch.optim.AdamW(params, lr=float(tcfg["learning_rate"]),
                                weight_decay=float(tcfg["weight_decay"]))
    elif opt_name == "adam":
        opt = torch.optim.Adam(params, lr=float(tcfg["learning_rate"]),
                               weight_decay=float(tcfg["weight_decay"]))
    else:
        raise ValueError(f"Unknown optimizer {opt_name}")

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{run_name}_best.pt"

    best_macro_f1 = -1.0
    best_state = None
    patience = int(tcfg.get("early_stopping_patience", 10))
    bad_epochs = 0
    history = []

    for epoch in range(1, int(tcfg["epochs"]) + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, criterion, opt, device,
                             grad_clip=float(tcfg.get("grad_clip", 1.0)))
        va = evaluate(model, val_loader, criterion, device, class_names)
        row = {
            "epoch": epoch,
            "train_loss": tr["loss"], "train_acc": tr["acc"],
            "val_loss": va["loss"], "val_acc": va["accuracy"],
            "val_macro_f1": va["macro_f1"], "val_weighted_f1": va["weighted_f1"],
            "epoch_time_s": round(time.time() - t0, 2),
        }
        history.append(row)
        if history_path:
            append_jsonl(history_path, {"run": run_name, **row})
        log.info(
            "[%s] ep %02d | tr_loss %.4f tr_acc %.3f | val_loss %.4f "
            "val_acc %.3f val_f1 %.4f (%.1fs)",
            run_name, epoch, tr["loss"], tr["acc"], va["loss"], va["accuracy"],
            va["macro_f1"], row["epoch_time_s"],
        )

        if va["macro_f1"] > best_macro_f1:
            best_macro_f1 = va["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            torch.save(
                {
                    "run_name": run_name,
                    "model_state": best_state,
                    "img_dim": getattr(model, "img_dim", None),
                    "txt_dim": getattr(model, "txt_dim", None),
                    "num_classes": len(class_names),
                    "hidden_dim": mcfg.get("hidden_dim", 256),
                    "dropout": mcfg.get("dropout", 0.3),
                    "use_mask": getattr(model, "use_mask", None),
                    "val_metrics": va,
                    "epoch": epoch,
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log.info("[%s] early stopping at epoch %d", run_name, epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_macro_f1": best_macro_f1, "history": history,
            "checkpoint": str(best_path)}


def _collate(batch):
    from src.data.dataset import collate
    return collate(batch)


def _build_criterion(cfg, targets_train, model, device):
    from src.training.losses import build_criterion
    num_classes = int(cfg["data"]["num_classes"])
    return build_criterion(cfg, targets_train, num_classes, device)
