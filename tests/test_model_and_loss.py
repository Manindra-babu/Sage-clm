"""Unit tests for Sage model shapes, L2 normalization, gradients, masking, and collapse metrics."""
import torch
from eval.evaluate import collapse_metrics
from losses.contrastive import contrastive_loss
from model.sage import SageModel


def test_shapes_and_normalization():
    model = SageModel(hidden_size=4096, width=1536, projection_dim=512)
    q = torch.randn(16, 4096)
    a = torch.randn(16, 4096)
    z_q, z_a, scale = model(q, a)

    assert z_q.shape == (16, 512)
    assert z_a.shape == (16, 512)
    assert torch.allclose(z_q.norm(dim=-1), torch.ones(16), atol=1e-5)
    assert torch.allclose(z_a.norm(dim=-1), torch.ones(16), atol=1e-5)
    assert 0.0 < scale.item() <= 100.0


def test_score_options_single_pass():
    model = SageModel(hidden_size=64, width=32, projection_dim=16)
    q = torch.randn(4, 64)
    options = torch.randn(4, 5, 64)
    probs = model.score_options(q, options)
    assert probs.shape == (4, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_gradients_and_hard_negatives():
    model = SageModel(hidden_size=64, width=32, projection_dim=16)
    q = torch.randn(8, 64)
    a = torch.randn(8, 64)
    doc = torch.tensor([1, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    neg = torch.randn(8, 3, 64)
    neg_c = torch.tensor([3, 2, 0, 1, 3, 2, 1, 0], dtype=torch.long)

    z_q, z_a, scale = model(q, a)
    z_neg = model.encode_action(neg.view(-1, 64)).view(8, 3, 16)
    loss, info = contrastive_loss(z_q, z_a, scale, doc, z_neg=z_neg, neg_counts=neg_c)
    loss.backward()

    assert torch.isfinite(loss)
    assert 0.0 <= info["top1_inbatch"] <= 1.0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"


def test_collapse_metrics():
    z_good = torch.nn.functional.normalize(torch.randn(64, 32), dim=-1)
    m_good = collapse_metrics(z_good)
    assert m_good["erank"] > 10.0

    z_bad = torch.nn.functional.normalize(torch.ones(64, 32), dim=-1)
    m_bad = collapse_metrics(z_bad)
    assert m_bad["erank"] < 1.5
    assert m_bad["std"] < 1e-5
