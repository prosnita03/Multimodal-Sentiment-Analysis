"""CLI: evaluate trained checkpoints under all modality conditions + ablations.

Usage: python -m src.evaluation.run
"""
from __future__ import annotations

from src.evaluation.ablation import run_ablation
from src.data.dataset import ensure_features
from src.training.train import prepare_data
from src.utils.config import load_config
from src.utils.device import describe_device, get_device
from src.utils.logging import get_logger
from src.utils.seed import set_seed

log = get_logger("eval")


def main() -> None:
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))
    device = get_device(cfg["project"].get("device", "auto"))
    log.info("device: %s", describe_device(device))

    df, splits, _ = prepare_data(cfg)
    features = ensure_features(cfg, df)

    comp = run_ablation(cfg, features, splits, df, device)
    if comp:
        for name, m in comp["models"].items():
            for cond, met in m["conditions"].items():
                log.info("%-18s %-14s acc=%.4f macroF1=%.4f",
                         name, cond, met["accuracy"], met["macro_f1"])


if __name__ == "__main__":
    main()
