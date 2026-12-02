"""Max per-stock weight of the main repo's ranker_v0 at evaluation (seed 0), vs the 10% cap."""
import baselines as B
import common as C
import numpy as np
import ranker as R
import torch

P = C.load_panel()
model, mstats, _ = R.train(P, 0, "cpu")
M = B.train_moments(P)
for g in (3, 35):
    rec = {}
    qp = B.PluginQP(P.univ.shape[1], 252, g, C.COST)
    gs = torch.tensor([R.gstd(g)], dtype=torch.float32)
    @torch.no_grad()
    def pol(w, h, gg, c, qp=qp, gs=gs):
        A, b = B.lw_factor(B.trailing(P, w))
        x = qp.solve(np.full(len(b), M["mu_stock"]), A, b, h, P.fwd(w)[1].sum())
        z = torch.tensor(R.stock_features(P, w))[None]
        m = torch.tensor((R.market_features(P, w) - mstats[0]) / mstats[1], dtype=torch.float32)[None]
        t = lambda a: torch.tensor(a, dtype=torch.float32)[None]
        return model(z, m, t(x), t(h), gs)[0].numpy()
    C.backtest(P, P.weeks("val"), pol, g, record=rec)
    mx = np.array([v[1].max() for v in rec.values()])
    over = np.array([(v[1] > C.MAX_W + 1e-6).sum() for v in rec.values()])
    print(f"gamma={g}: max weight median {np.median(mx):.3f}, worst {mx.max():.3f}; "
          f"weeks over 10% cap: {(over > 0).mean():.0%}; stocks over cap per week (mean) {over.mean():.1f}")
