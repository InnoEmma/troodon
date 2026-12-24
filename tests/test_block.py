import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import BlockStack, GQA, RMSNorm, rope


def test_rope_relative_property():
    torch.manual_seed(0)
    S, D = 32, 64
    q_vec = torch.randn(1, 16, 1, D)
    k_vec = torch.randn(1, 16, 1, D)

    m, n, delta = 3, 7, 5

    q1 = torch.zeros(1, 16, S, D)
    k1 = torch.zeros(1, 16, S, D)
    q1[:, :, m : m + 1, :] = q_vec
    k1[:, :, n : n + 1, :] = k_vec

    q2 = torch.zeros(1, 16, S, D)
    k2 = torch.zeros(1, 16, S, D)
    q2[:, :, m + delta : m + delta + 1, :] = q_vec
    k2[:, :, n + delta : n + delta + 1, :] = k_vec

    dot1 = (rope(q1)[:, :, m, :] * rope(k1)[:, :, n, :]).sum(dim=-1)
    dot2 = (rope(q2)[:, :, m + delta, :] * rope(k2)[:, :, n + delta, :]).sum(dim=-1)

    assert torch.allclose(dot1, dot2, atol=1e-5, rtol=1e-5)


def test_rmsnorm_scale_invariance_and_unit_rms():
    torch.manual_seed(0)
    norm = RMSNorm(1024)
    with torch.no_grad():
        norm.gain.copy_(torch.linspace(0.5, 2.0, 1024))

    x = torch.randn(2, 16, 1024)
    assert torch.allclose(norm(2.0 * x), norm(x), atol=1e-5, rtol=1e-5)

    unit_x = x / torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True))
    expected = unit_x * norm.gain.view(1, 1, -1)
    assert torch.allclose(norm(unit_x), expected, atol=1e-5, rtol=1e-5)

    ones = torch.ones(2, 16, 1024)
    assert torch.allclose(norm(ones), norm.gain.view(1, 1, -1).expand_as(ones), atol=1e-5, rtol=1e-5)


def test_causal_mask():
    torch.manual_seed(0)
    gqa = GQA(
        embedding_dim=1024,
        num_heads=16,
        head_dims=64,
        num_kv_head=8,
        max_seq_len=512,
        base=100000,
    )
    x = torch.randn(2, 20, 1024)
    x_perturbed = x.clone()
    x_perturbed[:, 9:, :] += 5.0

    with torch.no_grad():
        y1 = gqa(x)
        y2 = gqa(x_perturbed)

    assert torch.allclose(y1[:, :9, :], y2[:, :9, :], atol=1e-6)
    assert (y1[:, 9:, :] - y2[:, 9:, :]).abs().max().item() > 1e-3


def test_shapes_and_backward():
    torch.manual_seed(0)
    stack = BlockStack(12)
    x = torch.randn(2, 259, 1024, requires_grad=True)

    out = stack(x)
    assert out.shape == (2, 259, 1024)
    assert torch.isfinite(out).all()

    out.pow(2).mean().backward()
    for name, param in stack.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_gqa_bad_divisibility_raises():
    with pytest.raises(AssertionError):
        GQA(
            embedding_dim=1024,
            num_heads=16,
            head_dims=64,
            num_kv_head=3,
            max_seq_len=512,
        )


def test_param_count():
    stack = BlockStack(12)
    total = sum(p.numel() for p in stack.parameters())
    assert total == 141_582_336, f"Expected 141,582,336 params, got {total:,}"
