"""End-to-end missing-modality inference test with random-weight models."""
import numpy as np
import torch

from src.data.dataset import FeatureDataset
from src.evaluation.evaluate import predict_dataset
from src.models.proposed_model import ProposedModel

IMG_DIM, TXT_DIM = 8, 6


def _mk_dataset(force, n=6):
    feats = {
        "img_ids": [str(i) for i in range(n)],
        "txt_ids": [str(i) for i in range(n)],
        "img_feats": torch.randn(n, IMG_DIM),
        "txt_feats": torch.randn(n, TXT_DIM),
        "img_dim": IMG_DIM, "txt_dim": TXT_DIM,
    }
    return FeatureDataset(list(range(n)), [0, 1, 2, 0, 1, 2], feats, {},
                          training=False, force_condition=force)


def test_predict_all_conditions():
    torch.manual_seed(0)
    model = ProposedModel(IMG_DIM, TXT_DIM, 3)
    for cond in ("full", "image_missing", "text_missing"):
        ds = _mk_dataset(cond)
        preds, probs = predict_dataset(model, ds, torch.device("cpu"), batch_size=4)
        assert preds.shape == (6,)
        assert probs.shape == (6, 3)
        assert np.allclose(probs.sum(1), 1.0, atol=1e-5)
        # verify mask actually applied inside dataset
        _, _, mask, _ = ds[0]
        expected = {"full": [1, 1], "image_missing": [0, 1],
                    "text_missing": [1, 0]}[cond]
        assert mask.tolist() == [float(v) for v in expected]
