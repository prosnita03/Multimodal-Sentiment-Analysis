import torch

from src.models.adaptive_feature_importance import AdaptiveFeatureImportance
from src.models.baseline import BaselineModel
from src.models.proposed_model import ProposedModel

IMG_DIM, TXT_DIM, NC = 16, 12, 3


def test_baseline_forward_full_and_missing():
    m = BaselineModel(IMG_DIM, TXT_DIM, NC)
    img = torch.randn(4, IMG_DIM)
    txt = torch.randn(4, TXT_DIM)
    for mask in (torch.ones(4, 2), torch.tensor([[0., 1.]] * 4),
                 torch.tensor([[1., 0.]] * 4)):
        logits = m(img, txt, mask)
        assert logits.shape == (4, NC)


def test_proposed_forward_returns_logits_and_weights():
    m = ProposedModel(IMG_DIM, TXT_DIM, NC)
    img = torch.randn(4, IMG_DIM)
    txt = torch.randn(4, TXT_DIM)
    mask = torch.ones(4, 2)
    logits, A = m(img, txt, mask)
    assert logits.shape == (4, NC)
    assert A.shape == (4, IMG_DIM + TXT_DIM)
    assert ((A > 0) & (A < 1)).all()


def test_proposed_mask_changes_output():
    torch.manual_seed(0)
    m = ProposedModel(IMG_DIM, TXT_DIM, NC).eval()
    img = torch.randn(2, IMG_DIM)
    txt = torch.randn(2, TXT_DIM)
    logits_full, _ = m(img, txt, torch.ones(2, 2))
    logits_miss, _ = m(img, txt, torch.tensor([[0., 1.], [1., 0.]]))
    assert not torch.allclose(logits_full, logits_miss)


def test_proposed_nomask_ignores_availability():
    torch.manual_seed(0)
    m = ProposedModel(IMG_DIM, TXT_DIM, NC, use_mask=False).eval()
    img = torch.randn(2, IMG_DIM)
    txt = torch.randn(2, TXT_DIM)
    l1, _ = m(img, txt, torch.ones(2, 2))
    l2, _ = m(img, txt, torch.tensor([[0., 1.], [1., 0.]]))
    # with use_mask=False the gate sees an all-ones mask regardless -> identical
    assert torch.allclose(l1, l2)


def test_afi_dimensions():
    fused_dim = IMG_DIM + TXT_DIM
    afi = AdaptiveFeatureImportance(fused_dim, hidden_dim=32)
    fused = torch.randn(3, fused_dim)
    mask = torch.ones(3, 2)
    out, A = afi(fused, mask)
    assert out.shape == (3, fused_dim)
    assert A.shape == (3, fused_dim)
