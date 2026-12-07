"""The published baselines produce valid portfolios under our constraints."""
import numpy as np
import pytest
import torch

from portfolio_ranker.config import MAX_W
from portfolio_ranker.model.published import DeepPPPNet, DLPONet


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


def test_deep_ppp_cash_scales_the_stock_mix_by_an_invested_share():
    torch.manual_seed(0)
    net = DeepPPPNet(12, n_market=4)
    allowed = torch.ones(3, 37, dtype=torch.bool)
    allowed[:, :2] = False
    z, m = torch.randn(3, 37, 12), torch.randn(3, 4)
    w = net(z, allowed, m)
    share = w.sum(1)
    assert (share > 0).all() and (share < 1).all()
    assert (w >= 0).all() and (w <= MAX_W + 1e-6).all() and (w[:, :2] == 0).all()
    plain = DeepPPPNet(12)
    plain.f.load_state_dict(net.f.state_dict())
    torch.testing.assert_close(w / share[:, None], plain(z, allowed))       # same stock mix, scaled


def test_dlpo_cash_holds_cash_and_respects_exclusions_and_cap():
    torch.manual_seed(0)
    net = DLPONet(37, cash=True)
    allowed = torch.ones(5, 37, dtype=torch.bool)
    allowed[:, 5] = False
    w = net(torch.randn(5, 50, 37), allowed)
    assert (w.sum(1) <= 1 + 1e-6).all() and (w.sum(1) < 1).all()
    assert (w <= MAX_W + 1e-6).all() and (w[:, 5] == 0).all()


def test_published_training_charges_turnover_on_drifted_holdings():
    from portfolio_ranker.training.published import drifted_previous
    w = torch.tensor([[0.5, 0.0], [0.5, 0.0]])
    r = torch.zeros(2, 5, 2)
    r[0, 0, 0] = 0.10                                   # stock 0 gains 10% in week 1
    h = drifted_previous(w, r, torch.zeros(2, 5))
    assert torch.allclose(h[0], torch.zeros(2))
    assert h[1, 0] == pytest.approx(0.55 / 1.05)        # trading back to 50% is real turnover
