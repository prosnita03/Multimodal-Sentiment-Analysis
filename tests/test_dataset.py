import numpy as np
import pytest
import torch

from src.data.dataset import FeatureDataset


def _features(img_dim=8, txt_dim=6, n=5):
    return {
        "img_ids": [str(i) for i in range(n)],
        "txt_ids": [str(i) for i in range(n)],
        "img_feats": torch.randn(n, img_dim),
        "txt_feats": torch.randn(n, txt_dim),
        "img_dim": img_dim,
        "txt_dim": txt_dim,
    }


def test_full_condition():
    feats = _features()
    ds = FeatureDataset([0, 1, 2], [0, 1, 2], feats,
                        {"p_drop_image": 0.0, "p_drop_text": 0.0},
                        training=False, force_condition="full")
    img, txt, mask, y = ds[0]
    assert mask.tolist() == [1.0, 1.0]
    assert torch.allclose(img, feats["img_feats"][0])
    assert torch.allclose(txt, feats["txt_feats"][0])


def test_image_missing_zeroes_and_masks():
    feats = _features()
    ds = FeatureDataset([0], [1], feats, {}, training=False,
                        force_condition="image_missing")
    img, txt, mask, y = ds[0]
    assert mask.tolist() == [0.0, 1.0]
    assert torch.all(img == 0)
    assert torch.allclose(txt, feats["txt_feats"][0])


def test_text_missing_zeroes_and_masks():
    feats = _features()
    ds = FeatureDataset([0], [1], feats, {}, training=False,
                        force_condition="text_missing")
    img, txt, mask, y = ds[0]
    assert mask.tolist() == [1.0, 0.0]
    assert torch.all(txt == 0)
    assert torch.allclose(img, feats["img_feats"][0])


def test_training_dropout_changes_mask():
    feats = _features()
    rng = np.random.default_rng(0)
    # force high dropout so at least one modality drops over many draws
    ds = FeatureDataset(list(range(5)), [0] * 5, feats,
                        {"p_drop_image": 0.9, "p_drop_text": 0.9},
                        training=True, rng=rng)
    masks = [ds[i][2].tolist() for i in range(5)]
    assert any(m != [1.0, 1.0] for m in masks)


def test_eval_never_drops_even_with_high_probs():
    feats = _features()
    ds = FeatureDataset([0, 1], [0, 0], feats,
                        {"p_drop_image": 1.0, "p_drop_text": 1.0},
                        training=False)  # no force_condition -> full
    for i in range(2):
        _, _, mask, _ = ds[i]
        assert mask.tolist() == [1.0, 1.0]
