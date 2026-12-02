"""The simple policy (ours): a GRU risk forecast, one shared stock mix, and a share invested per investor.

  mix    p    = the cost-aware Markowitz portfolio (gamma = 9, run along its own holdings) built with the GRU's
               volatility forecasts, rescaled to 100% invested and capped at 10% per stock; one mix for everyone
  share  x_i  = min(1, rho / gamma_i * exp(-c * kappa_i)),  rho = expected excess return / variance of the mix
               (the Merton share for a mix with that return and risk), lowered for loss aversion kappa
  then        no-trade bands on the mix (1%) and on the share (2%), and the loss-limit controller (C2)

Nothing here is trained: the only learned component is the GRU risk forecaster (panel/forecast.py). This is the
"untrained structure" of the certified ranker (model/certified.py with its zero-initialized tilt, exposure and
band heads), written out in closed form, and it computes exactly the same numbers. The report found that training
those heads or adding news, earnings and return forecasts to them did not improve the result; they remain
available as ablations (panel/experiment.py).

Guarantees, as for the certified ranker: C1 every investor holds w_i = x_i p and x_i is non-increasing in gamma
and kappa, so a more cautious investor never holds more of any stock; C2 the controller bounds each investor's
loss-limit breach rate.
"""
from __future__ import annotations

import torch
from torch import nn

from ..model.certified import _SP1, F_BOUND
from ..model.layers import EPS, cap_renorm


class MertonShare(nn.Module):
    """Drop-in for CertifiedPolicy in model.certified.family_step, without parameters.

    The constants are the certified ranker's neutral values: Merton exponent a = softplus(0.5413) ~ 1 on gamma,
    loss-aversion factor exp(-5 s kappa) with s = softplus(0.5413) / 2, bands softplus(0.5413) x (1%, 2%)."""

    def __init__(self, band_mix: float = 0.01, band_exposure: float = 0.02):
        super().__init__()
        self.init_kwargs = dict(band_mix=band_mix, band_exposure=band_exposure)
        self.band_scale = (band_mix, band_exposure)

    def mix(self, z, x_mix, allowed, cap):
        """The base mix itself (B, N), over the allowed stocks, capped."""
        s = torch.log(x_mix + EPS)
        return cap_renorm(torch.softmax(s.masked_fill(~allowed, float("-inf")), -1), cap)

    def exposure(self, m, rho, gamma, kappa, miss=None):
        """Target share invested (B, G): rho / gamma^a, lowered for loss aversion, at most 1."""
        zero = torch.zeros_like(rho)
        f = F_BOUND * torch.tanh(zero / F_BOUND)
        a = nn.functional.softplus(zero + _SP1)
        s = 0.5 * nn.functional.softplus(zero + _SP1)
        e = rho[:, None] * gamma ** (-a[:, None]) * torch.exp(f[:, None] - s[:, None] * kappa * 5)
        return torch.clamp(e, max=1.0)

    def bands(self, m, rho, miss=None):
        out = nn.functional.softplus(torch.zeros(rho.shape[0], 2, dtype=rho.dtype, device=rho.device) + _SP1)
        return self.band_scale[0] * out[:, 0], self.band_scale[1] * out[:, 1]
