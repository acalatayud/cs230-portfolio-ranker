"""Is the best of many configurations better than the baseline, once the number tried is allowed for?

    python src/experiments/significance.py
Uses every finished experiment that was run on both sets of folds (held-out years 2005-2013 and 2014-2018;
combined.py joins them), separately for standard and loss-averse investors, and prints the number of
configurations, the best selection score and the p-values of White's reality check and of its studentized form.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np

import combined as CB


def reality_check(D, block=4, reps=5000, seed=0):
    """D (configurations, weeks): weekly utility of each configuration minus the baseline's. A moving-block
    bootstrap of the weeks is applied to all configurations at once, so the size of the search and the
    correlation between configurations are accounted for.
    Returns (p_t, k_t, p_raw, k_raw): the studentized test (largest mean / standard error; the form of Hansen's
    SPA, which noisy bad configurations cannot dilute) and White's original reality check (largest mean), each
    with the index of the configuration that is best by that statistic."""
    n = D.shape[1]
    mean = D.mean(1)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    boot = np.empty((D.shape[0], reps), np.float32)
    for a in range(0, reps, 250):
        boot[:, a:a + 250] = D[:, idx[a:a + 250]].mean(2) - mean[:, None]
    se = boot.std(1) + 1e-12
    ok = se > 1e-7                                            # a configuration identical to the baseline has no t
    t = np.where(ok, mean / se, -np.inf)
    p_t = float(((boot[ok] / se[ok, None]).max(0) >= t.max()).mean())
    return p_t, int(t.argmax()), float((boot.max(0) >= mean.max()).mean()), int(mean.argmax())


if __name__ == '__main__':
    df, arrs = CB.table()
    for kappa in sorted(df.kappa.unique()):
        d = df[df.kappa == kappa]
        if len(d) < 5:
            continue
        D = np.stack([arrs[j].mean(0) for j in d.job_id])
        pt, kt, pr, kr = reality_check(D)
        print(f'kappa {kappa:g}: {len(d)} configurations on 2005-2018 ({D.shape[1]} weeks). Largest selection score '
              f'{d.iloc[kr].family}.{d.iloc[kr]["name"]} {5200 * D[kr].mean():+.2f} pp/yr, reality-check p = {pr:.3f}; '
              f'largest t {d.iloc[kt].family}.{d.iloc[kt]["name"]} {5200 * D[kt].mean():+.2f} pp/yr, studentized p = {pt:.3f}')
