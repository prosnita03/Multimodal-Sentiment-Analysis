"""CLI single-sample inference.

Usage:
  python -m src.inference.predict --checkpoint outputs/checkpoints/consistent_proposed_best.pt \
      --image path/to/img.jpg --text "feeling great today"
  python -m src.inference.predict --checkpoint ... --text "only text"   # text-only
  python -m src.inference.predict --checkpoint ... --image img.jpg       # image-only
"""
from __future__ import annotations

import argparse
import json

from PIL import Image

from src.inference.predict import Predictor
from src.utils.config import load_config
from src.utils.device import describe_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", default=None)
    ap.add_argument("--text", default=None)
    args = ap.parse_args()

    cfg = load_config()
    pred = Predictor(args.checkpoint, cfg)
    print(f"device: {describe_device(pred.device)} | run: {pred.ckpt.get('run_name')}")

    image = Image.open(args.image) if args.image else None
    res = pred.predict(image=image, text=args.text)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
