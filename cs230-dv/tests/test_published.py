"""The published baselines produce valid portfolios under our constraints."""
import numpy as np
import torch

from cs230_baselines.config import MAX_W
from cs230_baselines.published import DeepPPPNet, DLPONet


def test_deep_ppp_weights_are_valid_and_fully_invested():
    torch.manual_seed(0)
    net = DeepPPPNet(12)
    allowed = torch.ones(4, 37, dtype=torch.bool)
    allowed[:, :3] = False
    w = net(torch.randn(4, 37, 12) * 3, allowed)
    assert torch.allclose(w.sum(1), torch.ones(4), atol=1e-5)
    assert (w >= 0).all() and (w <= MAX_W + 1e-6).all() and (w[:, :3] == 0).all()


def test_untrained_deep_ppp_starts_near_equal_weight():
    net = DeepPPPNet(12)
    with torch.no_grad():
        net.f[-1].weight.zero_()
    w = net(torch.randn(2, 37, 12), torch.ones(2, 37, dtype=torch.bool))
    np.testing.assert_allclose(w.detach().numpy(), 1 / 37, atol=1e-6)


def test_dlpo_weights_are_valid():
    torch.manual_seed(0)
    net = DLPONet(37)
    w = net(torch.randn(5, 50, 37), torch.ones(5, 37, dtype=torch.bool))
    assert torch.allclose(w.sum(1), torch.ones(5), atol=1e-5) and (w <= MAX_W + 1e-6).all()
