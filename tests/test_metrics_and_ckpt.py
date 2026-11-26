import numpy as np
import torch

from src.evaluation.metrics import compute_metrics
from src.training.losses import class_weights_from_targets


def test_metrics_perfect():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = y.copy()
    m = compute_metrics(y, p, np.eye(3)[p], ["neg", "neu", "pos"])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["weighted_f1"] == 1.0
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_metrics_handles_imbalance():
    y = np.array([0] * 90 + [1] * 10)
    p = np.zeros_like(y)  # predict all class 0
    m = compute_metrics(y, p)
    assert m["accuracy"] == 0.9
    assert m["macro_f1"] < m["weighted_f1"]  # macro punishes the missed class


def test_class_weights_balanced():
    targets = [0] * 80 + [1] * 10 + [2] * 10
    w = class_weights_from_targets(targets, 3, torch.device("cpu"))
    # class 0 down-weighted relative to classes 1,2
    assert w[0] < w[1] and w[1] == w[2]


def test_checkpoint_roundtrip(tmp_path):
    """Proposed-model checkpoint saves and reloads with identical outputs."""
    from src.evaluation.evaluate import load_checkpoint
    from src.models.proposed_model import ProposedModel

    torch.manual_seed(0)
    model = ProposedModel(8, 6, 3, hidden_dim=16, dropout=0.1, use_mask=True)
    ckpt_path = tmp_path / "m.pt"
    torch.save({
        "run_name": "test", "model_state": model.state_dict(),
        "img_dim": 8, "txt_dim": 6, "num_classes": 3,
        "hidden_dim": 16, "dropout": 0.1, "use_mask": True,
    }, ckpt_path)
    loaded, ck = load_checkpoint(ckpt_path, torch.device("cpu"))
    model.eval()  # load_checkpoint returns eval-mode; match it
    img = torch.randn(2, 8); txt = torch.randn(2, 6); mask = torch.ones(2, 2)
    with torch.no_grad():
        l1, a1 = model(img, txt, mask)
        l2, a2 = loaded(img, txt, mask)
    assert torch.allclose(l1, l2) and torch.allclose(a1, a2)
