"""seq family: sequence encoders on each stock's 60-day window, transfer from the frozen forecaster embeddings, and a
hand-made "marginal risk to the baseline portfolio" input computed from the window's returns.

Every scorer here is   c = linear(z, lx, h, g)  +  extra term   (both parts start at zero, so epoch 0 is the baseline
and the linear part nests ref.linexpo's mix). Heavy parts (encoders) run only on the `top` stocks the baseline holds
most (gathered per row, default 64; the baseline holds at most ~60 and the top 64 carry > 99.999% of its weight); the
correction of every other stock is the linear term alone, which changes nothing because its log weight is log(1e-6).

Registered:
  scorers   seq_mrisk  linear on [z, lx, h, g] + risk features of each stock against the baseline portfolio
                       (beta, corr, vol, mrc, cov) from seq column 0 (daily return, globally standardized)
            seq_enc    linear part + encoder (gru | lstm | cnn | tf | patch | dlin) of the window of the top stocks,
                       then a head on [encoding, z, lx, h, g (, risk feats)]
            seq_emb    linear part + head on the frozen 128-d forecaster embeddings (optional bottleneck)
  exposure  seq_pvol   goal rule + bounded linear reaction to the current baseline portfolio's window risk:
                       log diversification ratio sd_p / sum x_i sd_i over 60 and 20 days, log sd_p20 / sd_p60
  hooks     seq_l2     extra L2 penalty lam * sum p^2 on the scorer parameters whose name contains `match`
"""
import torch
import torch.nn as nn

from core import EXPOSURES, HOOKS, INFO, SCORERS, register, stock_dim, stock_tensor

BASE = ['z', 'lx', 'h', 'g']
SEQ_COLS = ['ret', 'ret_spy', 'logrange', 'ldv', 'spy', 'valid', 'sent', 'articles', 'has_news']
RISK = ('beta', 'corr', 'vol', 'mrc', 'cov', 'dbeta')


def xs_std(v, clip=4.0):
    """z-score across the row's stocks (dim 1), clipped."""
    m, s = v.mean(1, keepdim=True), v.std(1, keepdim=True) + 1e-6
    return ((v - m) / s).clamp(-clip, clip)


def risk_feats(b, feats, window=60):
    """(B,N,len(feats)) per-stock risk against the baseline portfolio over the last `window` days of seq.
    beta = cov(r_i, r_p) / var(r_p); corr; vol = sd(r_i); mrc = x_i beta_i (share of the portfolio variance);
    cov = cov(r_i, r_p) (standardized units); dbeta = beta over the last 20 days minus beta over the window. Returns are standardized by one global mean/sd, so all are invariant up to scale.
    Each feature is z-scored across the 500 stocks of the row."""
    seq = b['seq']
    x = b['x']
    xn = x / x.sum(1, keepdim=True).clamp(min=1e-9)

    def stats(L):
        r, v = seq[:, :, -L:, 0], seq[:, :, -L:, 5]
        n = v.sum(-1).clamp(min=2)
        m = (r * v).sum(-1) / n
        rc = (r - m[..., None]) * v                                  # (B,N,L), 0 on invalid days
        p = (xn[..., None] * rc).sum(1)                               # (B,L) baseline portfolio, demeaned stocks
        p = p - p.mean(-1, keepdim=True)
        var_p = (p ** 2).mean(-1).clamp(min=1e-8)                    # (B,)
        cov = (rc * p[:, None, :]).sum(-1) / n                       # (B,N)
        vol = ((rc ** 2).sum(-1) / n).sqrt()
        return cov, vol, var_p

    cov, vol, var_p = stats(window)
    beta = cov / var_p[:, None]
    out = []
    for f in feats:
        if f == 'beta':
            out.append(beta)
        elif f == 'corr':
            out.append(cov / (vol * var_p[:, None].sqrt() + 1e-6))
        elif f == 'vol':
            out.append(vol)
        elif f == 'mrc':
            out.append(xn * beta)
        elif f == 'cov':
            out.append(cov)
        elif f == 'dbeta':
            c20, _, v20 = stats(20)
            out.append(c20 / v20[:, None] - beta)
        else:
            raise ValueError(f)
    return torch.stack([xs_std(o) for o in out], -1)


def zero_linear(n_in, n_out=1):
    lin = nn.Linear(n_in, n_out)
    nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)
    return lin


def gather_top(b, top):
    """Indices (B,K) of the K largest baseline weights per row."""
    return torch.topk(b['x'], min(top, b['x'].shape[1]), dim=1).indices


def scatter_rows(vals, idx, N):
    out = vals.new_zeros(vals.shape[0], N)
    return out.scatter(1, idx, vals)


@register(SCORERS, 'seq_mrisk')
class MRisk(nn.Module):
    """Linear on [z, lx, h, g, risk feats (, risk feats * (g - mean))]. cfg: feats (list of RISK), window (60),
    ginter (False: also feats x g, so the slope can depend on the investor), base (True: keep the 12 base inputs)."""

    def __init__(self, cfg, info):
        super().__init__()
        self.feats, self.window = cfg.get('feats', ['beta']), cfg.get('window', 60)
        self.ginter, self.base = cfg.get('ginter', False), cfg.get('base', True)
        n = (stock_dim(BASE) if self.base else 0) + len(self.feats) * (2 if self.ginter else 1)
        self.head = zero_linear(n)

    def forward(self, b):
        rf = risk_feats(b, self.feats, self.window)
        parts = [stock_tensor(b, BASE)] if self.base else []
        parts.append(rf)
        if self.ginter:
            parts.append(rf * b['g'][:, None, None])
        return self.head(torch.cat(parts, -1)).squeeze(-1)


class Encoder(nn.Module):
    """(M, L, F) -> (M, d)."""

    def __init__(self, kind, F, d, dropout, L=60, patch=5, heads=2):
        super().__init__()
        self.kind = kind
        if kind in ('gru', 'lstm'):
            self.rnn = getattr(nn, kind.upper())(F, d, num_layers=1, batch_first=True)
        elif kind == 'cnn':                                          # dilated causal-ish TCN, receptive field 31
            self.inp = nn.Linear(F, d)                                 # convs as shifted copies + Linear:
            self.dil = (1, 2, 4, 8)                                    # cudnn's conv sublibrary fails to load here
            self.convs = nn.ModuleList(nn.Linear(3 * d, d) for _ in self.dil)
        elif kind == 'tf':
            self.inp = nn.Linear(F, d)
            self.pos = nn.Parameter(0.02 * torch.randn(1, L, d))
            self.tf = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=dropout, batch_first=True, norm_first=True)
            self.norm = nn.LayerNorm(d)
        elif kind == 'patch':
            self.patch = patch
            self.inp = nn.Linear(F * patch, d)
            self.pos = nn.Parameter(0.02 * torch.randn(1, L // patch, d))
            self.tf = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=dropout, batch_first=True, norm_first=True)
            self.norm = nn.LayerNorm(d)
        elif kind == 'dlin':                                         # DLinear-like: per-channel linear map L -> d/F
            self.k = max(1, d // F)
            self.lin = nn.Linear(L, self.k)
        else:
            raise ValueError(kind)
        self.drop = nn.Dropout(dropout)
        self.d = self.k * F if kind == 'dlin' else d

    def forward(self, s):
        if self.kind in ('gru', 'lstm'):
            _, h = self.rnn(s)
            h = h[0] if self.kind == 'lstm' else h
            e = h[-1]
        elif self.kind == 'cnn':
            v = self.inp(s)                                            # (M,L,d)
            for k, c in zip(self.dil, self.convs):                     # causal: day t sees t, t-k, t-2k
                pad = nn.functional.pad(v, (0, 0, 2 * k, 0))
                L = v.shape[1]
                v = v + torch.relu(c(torch.cat([pad[:, :L], pad[:, k:k + L], pad[:, 2 * k:2 * k + L]], -1)))
            e = 0.5 * (v.mean(1) + v[:, -1])
        elif self.kind == 'tf':
            v = self.tf(self.inp(s) + self.pos)
            e = self.norm(v.mean(1))
        elif self.kind == 'patch':
            M, L, F = s.shape
            v = s.reshape(M, L // self.patch, self.patch * F)
            v = self.tf(self.inp(v) + self.pos)
            e = self.norm(v.mean(1))
        else:
            e = self.lin(s.transpose(1, 2)).reshape(s.shape[0], -1)
        return self.drop(e)


@register(SCORERS, 'seq_enc')
class SeqEnc(nn.Module):
    """c = linear(z, lx, h, g) + head([enc(seq window), z, lx, h, g (, risk)]) on the `top` stocks held most.
    cfg: enc (gru | lstm | cnn | tf | patch | dlin), d (hidden), cols (seq columns by name, default all 9),
    window (last L days), dropout (on the encoding and in the transformer), in_dropout (whole input days), hw (head
    width; 0 = linear head), top (64), risk (list of RISK names appended to the head input), base (True)."""

    def __init__(self, cfg, info):
        super().__init__()
        names = cfg.get('cols', SEQ_COLS)
        self.cols = [SEQ_COLS.index(n) for n in names]
        self.window, self.top, self.risk = cfg.get('window', 60), cfg.get('top', 64), cfg.get('risk', [])
        self.base = zero_linear(stock_dim(BASE)) if cfg.get('base', True) else None
        dr = cfg.get('dropout', 0.2)
        self.enc = Encoder(cfg.get('enc', 'gru'), len(self.cols), cfg.get('d', 16), dr, L=self.window,
                           patch=cfg.get('patch', 5))
        self.in_drop = cfg.get('in_dropout', 0.0)
        n_in = self.enc.d + stock_dim(BASE) + len(self.risk)
        hw = cfg.get('hw', 8)
        if hw:
            self.head = nn.Sequential(nn.Linear(n_in, hw), nn.ReLU(), nn.Dropout(dr), zero_linear(hw))
        else:
            self.head = zero_linear(n_in)

    def forward(self, b):
        B_, N = b['x'].shape
        c = self.base(stock_tensor(b, BASE)).squeeze(-1) if self.base is not None else b['x'].new_zeros(B_, N)
        idx = gather_top(b, self.top)                                                    # (B,K)
        K = idx.shape[1]
        s = b['seq'][:, :, -self.window:, :][..., self.cols]
        s = torch.gather(s, 1, idx[:, :, None, None].expand(B_, K, s.shape[2], s.shape[3]))
        s = s.reshape(B_ * K, s.shape[2], s.shape[3])
        if self.training and self.in_drop:
            s = s * (torch.rand(s.shape[0], s.shape[1], 1, device=s.device) > self.in_drop).float()
        e = self.enc(s).reshape(B_, K, -1)
        tab = torch.gather(stock_tensor(b, BASE), 1, idx[:, :, None].expand(B_, K, stock_dim(BASE)))
        parts = [e, tab]
        if self.risk:
            rf = risk_feats(b, self.risk)
            parts.append(torch.gather(rf, 1, idx[:, :, None].expand(B_, K, rf.shape[-1])))
        v = self.head(torch.cat(parts, -1)).squeeze(-1)                                 # (B,K)
        return c + scatter_rows(v, idx, N)


@register(SCORERS, 'seq_emb')
class SeqEmb(nn.Module):
    """c = linear(z, lx, h, g) + head([P emb, z, lx, h, g]) with the frozen 128-d forecaster embeddings
    (first 64: risk GRU, last 64: return GRU). cfg: part (both | vol | alpha), r (bottleneck width; 0 = the head
    sees the embedding directly), hw (head width; 0 = linear), dropout (on the embedding input), top (64; 0 = all)."""

    def __init__(self, cfg, info):
        super().__init__()
        part = cfg.get('part', 'both')
        self.sl = dict(both=slice(0, 128), vol=slice(0, 64), alpha=slice(64, 128))[part]
        n_e = self.sl.stop - self.sl.start
        self.top, r, hw = cfg.get('top', 64), cfg.get('r', 0), cfg.get('hw', 0)
        self.base = zero_linear(stock_dim(BASE)) if cfg.get('base', True) else None
        self.drop = nn.Dropout(cfg.get('dropout', 0.2))
        self.emb_proj = nn.Linear(n_e, r, bias=False) if r else None
        n_in = (r or n_e) + stock_dim(BASE)
        if hw:
            self.head = nn.Sequential(nn.Linear(n_in, hw), nn.ReLU(), nn.Dropout(cfg.get('dropout', 0.2)),
                                      zero_linear(hw))
        else:
            self.head = zero_linear(n_in)

    def forward(self, b):
        B_, N = b['x'].shape
        tab = stock_tensor(b, BASE)
        c = self.base(tab).squeeze(-1) if self.base is not None else b['x'].new_zeros(B_, N)
        e = b['emb'][..., self.sl]
        if self.top:
            idx = gather_top(b, self.top)
            K = idx.shape[1]
            e = torch.gather(e, 1, idx[:, :, None].expand(B_, K, e.shape[-1]))
            tab = torch.gather(tab, 1, idx[:, :, None].expand(B_, K, tab.shape[-1]))
        e = self.drop(e)
        if self.emb_proj is not None:
            e = self.emb_proj(e)
        v = self.head(torch.cat([e, tab], -1)).squeeze(-1)
        return c + (scatter_rows(v, idx, N) if self.top else v)


@register(HOOKS, 'seq_l2')
class L2:
    """Extra L2 penalty lam * sum p^2 on the scorer parameters whose name contains `match` (e.g. 'enc', 'head',
    'emb_proj'); the scorer's own wd still applies to everything."""

    def __init__(self, cfg, ctx):
        self.lam, m = cfg.get('lam', 1e-2), cfg.get('match', 'head')
        self.params = [p for n, p in ctx.model.scorer.named_parameters() if m in n]

    def penalty(self, w, inp, ctx):
        return self.lam * sum((p ** 2).sum() for p in self.params)


def port_feats(b, feats):
    """(B,F) scale-free risk of the current baseline portfolio from the window returns: dr60, dr20 (log of sd_p over
    the x-weighted mean stock sd, 60 / 20 days), rise (log sd_p20 / sd_p60), sd_p60 measured in units of the mean
    stock sd is dr60."""
    seq, x = b['seq'], b['x']
    xn = x / x.sum(1, keepdim=True).clamp(min=1e-9)
    idx = gather_top(b, 64)
    B_, K = idx.shape
    xk = torch.gather(xn, 1, idx)
    r = torch.gather(seq[..., 0], 1, idx[:, :, None].expand(B_, K, seq.shape[2]))       # (B,K,60)
    v = torch.gather(seq[..., 5], 1, idx[:, :, None].expand(B_, K, seq.shape[2]))

    def sds(L):
        rr, vv = r[..., -L:], v[..., -L:]
        n = vv.sum(-1).clamp(min=2)
        rc = (rr - ((rr * vv).sum(-1) / n)[..., None]) * vv
        p = (xk[..., None] * rc).sum(1)
        sd_p = (p - p.mean(-1, keepdim=True)).pow(2).mean(-1).sqrt()
        sd_i = ((rc ** 2).sum(-1) / n).sqrt()
        return sd_p.clamp(min=1e-6), (xk * sd_i).sum(1).clamp(min=1e-6)

    p60, s60 = sds(60)
    p20, s20 = sds(20)
    out = dict(dr60=torch.log(p60 / s60), dr20=torch.log(p20 / s20), rise=torch.log(p20 / p60))
    return torch.stack([out[f] for f in feats], -1)


@register(EXPOSURES, 'seq_pvol')
class PVolExposure(nn.Module):
    """log k = a - b (g - g_min) + S tanh(delta / S), delta = sum_j (c_j + d_j (g - g_min)) (f_j - m_j), f from
    port_feats (cfg feats, default ['dr60', 'rise']) times cfg scale (5: about unit sd); m learnable centers (init cfg
    centers, in scaled units, or 0). Zero when untrained."""

    def __init__(self, cfg, info):
        super().__init__()
        self.feats, self.S = cfg.get('feats', ['dr60', 'rise']), cfg.get('bound', 1.0)
        F = len(self.feats)
        self.ea, self.eb = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))
        self.c, self.d = nn.Parameter(torch.zeros(F)), nn.Parameter(torch.zeros(F))
        self.m = nn.Parameter(torch.tensor(cfg.get('centers', [0.0] * F), dtype=torch.float32))
        self.inter, self.scale = cfg.get('gamma_inter', True), cfg.get('scale', 5.0)

    def forward(self, b):
        f, dg = self.scale * port_feats(b, self.feats), b['g'] - INFO['gmin']
        delta = ((f - self.m) * (self.c + (self.d * dg[:, None] if self.inter else 0))).sum(1)
        return self.S * torch.tanh(delta / self.S) + self.ea - self.eb * dg

    def project(self):
        import ranker as R
        with torch.no_grad():
            self.ea.clamp_(*R.A_RANGE), self.eb.clamp_(*R.B_RANGE)
