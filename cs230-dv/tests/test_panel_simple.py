"""The simple policy (panel/simple.py) is the certified ranker's untrained structure in closed form."""
import pytest
import torch

from portfolio_ranker.goals import LOSS_AVERSION
from portfolio_ranker.model.certified import CertifiedPolicy, family_step
from portfolio_ranker.panel.simple import MertonShare


def _inputs(B=3, N=25, F=9, M=4, G=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, N, F, generator=g)
    m = torch.randn(B, M, generator=g)
    x_mix = torch.rand(B, N, generator=g) * (torch.rand(B, N, generator=g) > 0.3)
    allowed = torch.ones(B, N, dtype=torch.bool)
    A = torch.randn(B, 5, N, generator=g) * 0.01
    cov = lambda q: (torch.einsum("bkn,bn->bk", A, q) ** 2).sum(1) + (1e-4 * q ** 2).sum(1)
    mu = torch.rand(B, generator=g) * 0.003
    p_prev = torch.softmax(torch.randn(B, N, generator=g), -1)
    x_prev = torch.rand(B, G, generator=g)
    gamma = torch.tensor([3.0, 9.0, 18.0, 35.0]).expand(B, G)
    kappa = torch.tensor([0.0, LOSS_AVERSION, 0.0, 0.0]).expand(B, G)
    miss = torch.randn(B, generator=g)
    return z, m, x_mix, allowed, cov, mu, p_prev, x_prev, gamma, kappa, miss


@pytest.mark.parametrize("use_band", [True, False])
@pytest.mark.parametrize("seed", [0, 1])
def test_closed_form_equals_untrained_network(use_band, seed):
    z, m, x_mix, allowed, cov, mu, p_prev, x_prev, gamma, kappa, miss = _inputs(seed=seed)
    torch.manual_seed(seed)
    net = CertifiedPolicy(z.shape[-1], m.shape[-1]).eval()
    with torch.no_grad():
        a = family_step(net, z, m, x_mix, allowed, cov, mu, p_prev, x_prev, gamma, kappa, use_band, miss=miss)
        b = family_step(MertonShare(), z, m, x_mix, allowed, cov, mu, p_prev, x_prev, gamma, kappa, use_band,
                        miss=miss)
    for u, v in zip(a, b, strict=True):
        assert torch.equal(u, v)


def test_share_is_monotone_in_caution_and_capped():
    z, m, x_mix, allowed, cov, mu, p_prev, x_prev, gamma, kappa, miss = _inputs()
    rho = torch.tensor([0.5, 20.0, 200.0])
    e = MertonShare().exposure(m, rho, gamma, kappa)
    assert (e <= 1).all() and (e >= 0).all()
    plain = e[:, [0, 2, 3]]                                     # kappa = 0, gamma 3 < 18 < 35
    assert (plain[:, :-1] >= plain[:, 1:]).all()
    assert (e[:, 1] <= MertonShare().exposure(m, rho, gamma, torch.zeros_like(kappa))[:, 1]).all()
