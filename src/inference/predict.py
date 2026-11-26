"""Single-sample / batch inference for the Streamlit demo and CLI.

Loads a checkpoint, encodes a user-supplied image and/or text on the fly
using the SAME frozen encoders as training, builds the availability mask,
and returns class probabilities. Works for all three conditions:
full, image_missing (text only), text_missing (image only).
"""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from src.data.preprocessing import build_image_transform
from src.evaluation.evaluate import load_checkpoint
from src.models.text_encoder import SentenceTransformerEncoder
from src.utils.config import load_config
from src.utils.device import get_device


class Predictor:
    """Holds a trained checkpoint + encoders for repeated inference."""

    def __init__(self, checkpoint_path: str | Path, cfg: dict | None = None,
                 device: torch.device | None = None):
        self.cfg = cfg or load_config()
        self.device = device or get_device(self.cfg["project"].get("device", "auto"))
        self.model, self.ckpt = load_checkpoint(checkpoint_path, self.device)
        self.class_names = self.cfg["data"]["class_names"]

        img_cfg = self.cfg["encoders"]["image"]
        self.img_transform = build_image_transform(img_cfg.get("image_size", 224))
        from src.models.image_encoder import build_image_encoder
        self.img_encoder, _ = build_image_encoder(img_cfg, device=self.device)
        self.img_encoder.eval()
        txt_cfg = self.cfg["encoders"]["text"]
        self.text_enc = SentenceTransformerEncoder(
            model_name=txt_cfg.get("name", "sentence-transformers/all-MiniLM-L6-v2"),
            max_seq_length=int(txt_cfg.get("max_seq_length", 64)),
            finetune=False, device=self.device,
        )
        # sanity: dims must match checkpoint
        assert self.text_enc.dim == self.ckpt["txt_dim"], (
            f"text encoder dim {self.text_enc.dim} != checkpoint {self.ckpt['txt_dim']}"
        )

    # -- feature helpers ---------------------------------------------------- #
    def _image_feat(self, pil_image: Image.Image | None) -> torch.Tensor:
        if pil_image is None:
            return torch.zeros(1, self.ckpt["img_dim"])
        t = self.img_transform(pil_image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.img_encoder(t)
        return feat.cpu()

    def _text_feat(self, text: str | None) -> torch.Tensor:
        if text is None or not text.strip():
            return torch.zeros(1, self.ckpt["txt_dim"])
        with torch.no_grad():
            emb = self.text_enc([text.strip()])
        return emb.cpu()

    # -- public API ---------------------------------------------------------- #
    @torch.no_grad()
    def predict(self, image: Image.Image | None = None,
                text: str | None = None) -> dict:
        """Predict sentiment. Pass image=None for text-only, text=None/empty
        for image-only. Both None raises."""
        has_img = image is not None
        has_txt = text is not None and bool(text.strip())
        if not has_img and not has_txt:
            raise ValueError("At least one modality (image or text) is required.")

        img_feat = self._image_feat(image if has_img else None).to(self.device)
        txt_feat = self._text_feat(text if has_txt else None).to(self.device)
        mask = torch.tensor([[1.0 if has_img else 0.0,
                              1.0 if has_txt else 0.0]], device=self.device)

        out = self.model(img_feat, txt_feat, mask)
        logits = out[0] if isinstance(out, tuple) else out
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred_idx = int(probs.argmax())
        importance = out[1][0].cpu().numpy() if isinstance(out, tuple) else None

        condition = ("full" if has_img and has_txt
                     else "image_missing" if has_txt
                     else "text_missing")

        result = {
            "condition": condition,
            "predicted_class": self.class_names[pred_idx],
            "predicted_index": pred_idx,
            "probabilities": {n: float(p) for n, p in zip(self.class_names, probs)},
            "run_name": self.ckpt.get("run_name"),
        }
        if importance is not None:
            result["importance_weights"] = importance.tolist()
            result["img_dim"] = self.ckpt["img_dim"]
            result["txt_dim"] = self.ckpt["txt_dim"]
        return result
