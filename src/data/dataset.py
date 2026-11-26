"""Dataset + frozen-encoder feature extraction/caching.

Design decision (documented in docs/research_notes.md):
both encoders are used FROZEN. Features are extracted once, cached to
``data/processed/features/`` and reused for every training run. This makes
CPU training cheap and guarantees identical features across all models and
ablations. ``finetune: true`` in config is accepted by the encoder wrappers
but is not exercised by the default pipeline.

Missing-modality convention
---------------------------
A missing modality is a ZERO vector of the encoder's feature dimension, plus
an explicit availability mask ``m = [m_img, m_txt] in {0,1}^2`` that is passed
to the Adaptive Feature Importance module. Nothing is ever run through an
encoder for an absent modality.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import build_image_transform
from src.utils.logging import get_logger

log = get_logger("features")

FEATURES_DIRNAME = "features"


# --------------------------------------------------------------------------- #
# Feature extraction (run once, cached)
# --------------------------------------------------------------------------- #
def _features_dir(cfg: dict) -> Path:
    d = Path(cfg["paths"]["processed_dir"]) / FEATURES_DIRNAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def extract_image_features(cfg: dict, sample_ids: list[int]) -> None:
    """Extract frozen image-encoder features for the given sample IDs."""
    from src.models.image_encoder import build_image_encoder

    raw_dir = Path(cfg["paths"]["raw_data_dir"])
    data_dir = raw_dir / "data"
    img_cfg = cfg["encoders"]["image"]
    device = torch.device("cpu")  # CPU extraction is fine and deterministic

    encoder, dim = build_image_encoder(img_cfg, device=device)
    transform = build_image_transform(img_cfg.get("image_size", 224))

    feats = torch.zeros(len(sample_ids), dim, dtype=torch.float32)
    bs = int(img_cfg.get("batch_size", 64))
    from PIL import Image

    for start in range(0, len(sample_ids), bs):
        chunk = sample_ids[start : start + bs]
        tensors = []
        keep = []
        for offset, sid in enumerate(chunk):
            p = data_dir / f"{sid}{cfg['data']['image_ext']}"
            try:
                tensors.append(transform(Image.open(p).convert("RGB")))
                keep.append(start + offset)
            except Exception as e:  # corrupt image -> zero vector, logged
                log.warning("image %s unreadable: %s", sid, e)
        if not tensors:
            continue
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            out = encoder(batch)
        for row, val in zip(keep, out.cpu()):
            feats[row] = val
        log.info("image features %d/%d", min(start + bs, len(sample_ids)), len(sample_ids))

    _features_dir(cfg).joinpath("image_features.pt").write_bytes(b"")  # touch
    torch.save(
        {"sample_ids": sample_ids, "features": feats, "dim": dim,
         "encoder": img_cfg["name"]},
        _features_dir(cfg) / "image_features.pt",
    )
    log.info("saved image features: %s x %d", feats.shape, dim)


def extract_text_features(cfg: dict, sample_ids: list[int]) -> None:
    """Extract frozen sentence-embedding features for the given sample IDs."""
    from src.models.text_encoder import build_text_embedder

    raw_dir = Path(cfg["paths"]["raw_data_dir"])
    data_dir = raw_dir / "data"
    txt_cfg = cfg["encoders"]["text"]

    embedder, dim = build_text_embedder(txt_cfg)

    texts: list[str] = []
    valid_rows: list[int] = []
    for row, sid in enumerate(sample_ids):
        p = data_dir / f"{sid}{cfg['data']['text_ext']}"
        try:
            # tweets contain non-UTF-8 bytes; decode lossily (see audit)
            with open(p, "rb") as f:
                texts.append(f.read().decode("utf-8", errors="replace").strip())
            valid_rows.append(row)
        except Exception as e:
            log.warning("text %s unreadable: %s", sid, e)

    feats = torch.zeros(len(sample_ids), dim, dtype=torch.float32)
    if texts:
        embs = embedder.encode(
            texts,
            batch_size=int(txt_cfg.get("batch_size", 128)),
            show_progress_bar=True,
            convert_to_tensor=True,
        )
        embs = embs.float().cpu()
        for row, vec in zip(valid_rows, embs):
            feats[row] = vec

    torch.save(
        {"sample_ids": sample_ids, "features": feats, "dim": dim,
         "encoder": txt_cfg["name"]},
        _features_dir(cfg) / "text_features.pt",
    )
    log.info("saved text features: %s x %d", feats.shape, dim)


def _all_usable_ids(cfg: dict) -> list[int]:
    """All usable sample IDs from the audit (independent of label strategy),
    so one feature cache serves every strategy."""
    usable_csv = Path(cfg["paths"]["processed_dir"]) / "usable_labels.csv"
    if usable_csv.exists():
        df = pd.read_csv(usable_csv, dtype={"sample_id": str})
        return sorted(int(s) for s in df["sample_id"])
    return []


def ensure_features(cfg: dict, df: pd.DataFrame) -> dict[str, torch.Tensor]:
    """Return feature cache dict, extracting+caching over ALL usable IDs
    (not just the active strategy's subset) so the cache is strategy-agnostic."""
    fdir = _features_dir(cfg)
    img_path = fdir / "image_features.pt"
    txt_path = fdir / "text_features.pt"

    sample_ids = _all_usable_ids(cfg)
    if not sample_ids:
        sample_ids = sorted(int(s) for s in df["sample_id"])

    if not img_path.exists():
        log.info("extracting image features for %d samples ...", len(sample_ids))
        extract_image_features(cfg, sample_ids)
    if not txt_path.exists():
        log.info("extracting text features for %d samples ...", len(sample_ids))
        extract_text_features(cfg, sample_ids)

    img_ckpt = torch.load(img_path, map_location="cpu", weights_only=False)
    txt_ckpt = torch.load(txt_path, map_location="cpu", weights_only=False)

    img_ids = [str(i) for i in img_ckpt["sample_ids"]]
    txt_ids = [str(i) for i in txt_ckpt["sample_ids"]]
    if img_ids != txt_ids:
        raise RuntimeError("image/text feature ID lists differ — re-extract both")

    return {
        "img_ids": img_ids,
        "txt_ids": txt_ids,
        "img_feats": img_ckpt["features"],
        "txt_feats": txt_ckpt["features"],
        "img_dim": int(img_ckpt["dim"]),
        "txt_dim": int(txt_ckpt["dim"]),
        "img_encoder": img_ckpt["encoder"],
        "txt_encoder": txt_ckpt["encoder"],
    }


# --------------------------------------------------------------------------- #
# Feature dataset
# --------------------------------------------------------------------------- #
class FeatureDataset(Dataset):
    """Yields (img_feat, txt_feat, mask, target) for a list of sample IDs.

    ``training=True`` applies modality dropout (zero vector + mask=0) using
    the configured probabilities. Evaluation always uses the requested
    condition via ``force_condition``.
    """

    def __init__(
        self,
        sample_ids: list[int],
        targets: np.ndarray | list[int],
        features: dict[str, torch.Tensor],
        modality_cfg: dict,
        training: bool = False,
        force_condition: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        assert force_condition in (None, "full", "image_missing", "text_missing")
        self.ids = [str(i) for i in sample_ids]
        self.index = {sid: i for i, sid in enumerate(features["img_ids"])}
        self.rows = [self.index[sid] for sid in self.ids]
        self.targets = np.asarray(targets, dtype=np.int64)
        self.img_feats = features["img_feats"]
        self.txt_feats = features["txt_feats"]
        self.img_dim = features["img_dim"]
        self.txt_dim = features["txt_dim"]
        self.p_drop_img = float(modality_cfg.get("p_drop_image", 0.0))
        self.p_drop_txt = float(modality_cfg.get("p_drop_text", 0.0))
        self.training = training
        self.force_condition = force_condition
        self.rng = rng or np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.rows)

    def _apply_dropout(self, img: torch.Tensor, txt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_img = torch.ones(1)
        m_txt = torch.ones(1)
        img_out, txt_out = img, txt
        if self.training and self.force_condition is None:
            if self.rng.random() < self.p_drop_img:
                img_out = torch.zeros_like(img)
                m_img = torch.zeros(1)
            if self.rng.random() < self.p_drop_txt:
                txt_out = torch.zeros_like(txt)
                m_txt = torch.zeros(1)
        elif self.force_condition == "image_missing":
            img_out = torch.zeros_like(img)
            m_img = torch.zeros(1)
        elif self.force_condition == "text_missing":
            txt_out = torch.zeros_like(txt)
            m_txt = torch.zeros(1)
        mask = torch.cat([m_img, m_txt])
        return img_out, txt_out, mask

    def __getitem__(self, i: int):
        row = self.rows[i]
        img = self.img_feats[row].clone()
        txt = self.txt_feats[row].clone()
        img, txt, mask = self._apply_dropout(img, txt)
        return img, txt, mask, torch.tensor(self.targets[i], dtype=torch.long)


def collate(batch):
    imgs, txts, masks, targets = zip(*batch)
    return (
        torch.stack(imgs),
        torch.stack(txts),
        torch.stack(masks),
        torch.stack(targets),
    )


def build_datasets(cfg: dict, df: pd.DataFrame, splits: dict[str, list[int]]) -> tuple[dict, dict]:
    """Build train/val/test FeatureDatasets plus the feature cache dict."""
    features = ensure_features(cfg, df)
    modality_cfg = cfg["missing_modality"]

    id_to_target = dict(zip(df["sample_id"], df["target"]))

    datasets = {}
    for name in ("train", "val", "test"):
        ids = splits[name]
        targets = [id_to_target[i] for i in ids]
        datasets[name] = FeatureDataset(
            ids, targets, features, modality_cfg,
            training=(name == "train"),
        )
    return datasets, features
