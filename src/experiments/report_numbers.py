"""Every number of the rankers' section of final_report.md, computed from the backtests.

    python src/experiments/report_numbers.py     writes data/processed/results/report_*.csv
Development weeks: the 281 weeks 2015-01..2020-06 of compare_certified.py, seven investors. Test weeks:
2021-01-08..2023-11-24 (testrun.py). CE in % per year; differences are paired, with 95% intervals from the 4-week
block bootstrap. The tables:
    report_dev_levels.csv, report_test_levels.csv   CE per investor of cash, SPY + cash, the Markowitz references and
                                                    the rankers of shown.json, and each one's difference to the main baseline
    report_test_primary.csv            the comparison fixed before the test run: baseline, linear ranker, pinned rule
    report_test_risk_ratio.csv         realized over forecast variance of the baseline's portfolios on the test weeks
    report_long_history.csv            the two registered rankers on all 15.5 held-out years, by period
    report_certified_dev.csv           the certified pipeline's strategies (its own code) on the same development weeks
    report_rankers_vs_certified.csv    paired differences between the two families on those weeks
    report_network_runs.csv            train, train-dev and held-out gain of the experiments in configs.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.argv = sys.argv[:1]

import numpy as np
import pandas as pd

import baselines as B
import common as C
import folds as FD
import compare_certified as D

A = FD.EXP_OUT
OUT = 'data/processed/results'
TUNITS = f'{A}/testrun/units'
MAIN_CL = f'{A}/closed_loop'
EXT_CL = f'data/processed/ext/{A}/closed_loop'
TEST0 = pd.Timestamp(C.SPLITS['test'][0])
LIN, PIN = 'ref.linexpo.f4ceb006', 'robust.pivot_m13_miss26_s3.79545883'
LIN_LA, PIN_LA = 'ref.linexpo_la.40307b1a', 'robust.pivot_m13m26_la_s3.5dbe61aa'
INV = D.INVESTORS                                            # (key, gamma, kappa)
KEYS = [k for k, _, _ in INV]
JOBS, TWINS = D.joblist()
RES = {j: json.load(open(f'{D.JOBS}/{j}.json')) for j in JOBS}
NAME = {j: f"{RES[j]['family']}.{RES[j]['name']}" for j in JOBS}
REAL_SPLITS = {k: tuple(v) for k, v in C.SPLITS.items()}
EXTRA = {}


def boot(a, b=None):
    a = np.asarray(a, float)
    m, lo, hi = C.block_bootstrap_diff(a, np.zeros(len(a)) if b is None else np.asarray(b, float))
    return 100 * m, 100 * lo, 100 * hi


def cell(m, lo, hi):
    return f'{m:+.1f} [{lo:+.1f}, {hi:+.1f}]'


# ------------------------------------------------------------------ weekly scores

def dev_rows(arm, g):
    return D.weekly(arm, g)                                  # week, U, dloss, invested, turnover, period


def test_rows(arm, g):
    p = f'{TUNITS}/{arm}__test__g{g}.parquet'
    if not os.path.exists(p):
        return None
    d = pd.read_parquet(p)
    d = d[d.date >= TEST0].sort_values('week')
    return d.assign(period=d.date.dt.year.astype(str))


def la_arm(arm, test):
    """The model scored for the loss-averse gamma 9 investor."""
    if arm in D.REFS or arm in ('cash', 'spy_cash'):
        return arm
    if test and arm == LIN:
        return LIN_LA                                        # the loss-averse linear ranker named before the test
    return TWINS.get(arm, arm)


def scores(arm, test):
    """{investor key: Series of weekly scores indexed by week} and the rows, or None if a backtest is missing."""
    out, rows = {}, {}
    for key, g, kappa in INV:
        src = la_arm(arm, test) if kappa > 0 else arm
        d = EXTRA[test].get((src, g)) if src in ('cash', 'spy_cash') else (test_rows if test else dev_rows)(src, g)
        if d is None:
            return None, None
        out[key] = pd.Series((d.U - kappa * d.dloss).to_numpy(), index=d.week.to_numpy())
        rows[key] = d
    return out, rows


# ------------------------------------------------------------------ cash and SPY + cash

def simple_arms():
    """Cash and SPY + cash on the development periods and on the test weeks: {test: {(arm, gamma): rows}}."""
    out = {False: {}, True: {}}
    P = C.load_panel()
    N = P.univ.shape[1]

    def run(weeks, period, test):
        M = B.train_moments(P)
        for g in D.GAMMAS:
            c = C.backtest(P, weeks, lambda w, h, gg, cc: np.zeros(N), g, name='cash').assign(period=period)
            s = B.spy_cash(P, weeks, g, min(1.0, M['spy_ratio'] / g)).assign(period=period)
            s['dloss'] = 0.0                                  # recomputed below
            for name, d in (('cash', c), ('spy_cash', s)):
                out[test].setdefault((name, g), []).append(d)

    for period, (fold, split) in D.PERIODS.items():
        C.SPLITS.clear(), C.SPLITS.update(REAL_SPLITS)
        if fold == 'real':
            weeks = P.weeks(split)
        else:
            weeks = FD.fold_weeks(P, fold)['val']
            FD.patch_splits(P, fold)
        run(weeks, period, False)
    C.SPLITS.clear(), C.SPLITS.update(REAL_SPLITS)
    run(P.weeks('test'), 'test', True)
    for test in out:
        for k, parts in out[test].items():
            d = pd.concat(parts, ignore_index=True).sort_values('week')
            if k[0] == 'spy_cash':                            # daily losses of the SPY + cash path
                dl = []
                for w, share in zip(d.week, d.invested):
                    t = P.dec_idx[w]
                    R, _ = C.hold_week(np.array([share]), P.spy_ret[t + 1:t + 1 + C.H][:, None], P.rf[t + 1:t + 1 + C.H])
                    dl.append(float(np.maximum(-R, 0).sum()))
                d['dloss'] = dl
            if test:
                d = d.assign(period=pd.to_datetime(d.date).dt.year.astype(str))
            out[test][k] = d
    return out


# ------------------------------------------------------------------ tables

def levels_and_diffs(test):
    """One row per strategy: CE per investor and their average; difference to the main baseline (average of
    seven, average of the four training investors, and per investor) with intervals; share invested, turnover."""
    base, _ = scores('base', test)
    lev = []
    for arm in ['cash', 'spy_cash'] + D.REFS + JOBS:
        s, rows = scores(arm, test)
        if s is None:
            continue
        rec = dict(arm=arm, label={'cash': 'All cash', 'spy_cash': 'SPY + cash'}.get(arm) or D.REF_LABEL.get(arm) or NAME[arm])
        df = pd.DataFrame(s)
        for k in KEYS:
            rec[k] = 5200 * df[k].mean()
            rec[f'{k}_inv'], rec[f'{k}_to'] = rows[k].invested.mean(), rows[k].turnover.mean()
        rec['avg7'], rec['n'] = 5200 * df.mean(axis=1).mean(), len(df)
        if arm != 'base':
            bd = pd.DataFrame(base).loc[df.index]
            rec['d_avg7'], rec['d_lo'], rec['d_hi'] = boot(df.mean(axis=1), bd.mean(axis=1))
            four = ['g3', 'g9', 'g18', 'g35']
            rec['d_avg4'], rec['d4_lo'], rec['d4_hi'] = boot(df[four].mean(axis=1), bd[four].mean(axis=1))
            for k in KEYS:
                rec[f'd_{k}'], rec[f'd_{k}_lo'], rec[f'd_{k}_hi'] = boot(df[k], bd[k])
        lev.append(rec)
    return pd.DataFrame(lev)


def primary_by_year():
    """The arms named before the test run, on the test weeks: mean of gamma 3, 9, 18, 35, standard and
    loss-averse, with the difference to the main baseline by year."""
    rows = []
    for kind, kappa, arms in (('standard', 0.0, {'linear ranker': LIN, 'pinned risk-miss rule': PIN}),
                              ('loss-averse', D.KAPPA, {'linear ranker': LIN_LA, 'pinned risk-miss rule': PIN_LA})):
        def mean4(arm):
            ds = [test_rows(arm, g) for g in (3, 9, 18, 35)]
            if any(d is None for d in ds):
                return None, None
            s = pd.concat([pd.Series((d.U - kappa * d.dloss).to_numpy(), index=d.week.to_numpy()) for d in ds], axis=1)
            return s, (ds[0].set_index('week').period, np.mean([d.invested.mean() for d in ds]))
        b, (per, binv) = mean4('base')
        rows.append(dict(investors=kind, strategy='main baseline', ce=5200 * b.mean(axis=1).mean(), invested=100 * binv,
                         **{f'ce{y}': 5200 * b.loc[per[per == y].index].mean(axis=1).mean() for y in ('2021', '2022', '2023')}))
        for name, arm in arms.items():
            a, meta = mean4(arm)
            if a is None:
                continue
            m, lo, hi = boot(a.mean(axis=1), b.mean(axis=1))
            rec = dict(investors=kind, strategy=name, job=arm, ce=5200 * a.mean(axis=1).mean(), d=m, lo=lo, hi=hi,
                       invested=100 * meta[1], n=len(a))
            for y in ('2021', '2022', '2023'):
                idx = per[per == y].index
                rec[f'ce{y}'] = 5200 * a.loc[idx].mean(axis=1).mean()
                rec[f'd{y}'] = 5200 * (a.loc[idx].mean(axis=1) - b.loc[idx].mean(axis=1)).mean()
            for j, g in enumerate((3, 9, 18, 35)):
                rec[f'g{g}'] = cell(*boot(a.iloc[:, j], b.iloc[:, j]))
            rows.append(rec)
    return pd.DataFrame(rows)


def risk_ratio_test():
    """Realized over forecast variance of the main baseline's own portfolios on the test weeks (and for single
    stocks), as in EXPERIMENTS.md section 13."""
    p = FD.base_path('realT')
    if not os.path.exists(p):
        return pd.DataFrame()
    P = C.load_panel()
    base = np.load(p)
    weeks = base['val_g3_weeks']
    sig = FD.fold_forecasts('realT', 'val')['sigma']
    keep = np.asarray(P.days[P.dec_idx[weeks]] >= TEST0)
    num, den = {g: 0.0 for g in (3, 9, 18, 35)}, {g: 0.0 for g in (3, 9, 18, 35)}
    sn = sd = 0.0
    for k, w in enumerate(weeks):
        if not keep[k]:
            continue
        Af, bf = B.lw_factor(B.trailing(P, w), vol=sig[k])
        r, rf = P.fwd(w)
        sn, sd = sn + (r ** 2).sum(), sd + (sig[k] ** 2).sum()
        for g in num:
            x = base[f'val_g{g}_x'][k].astype(np.float64)
            num[g] += (C.hold_week(x, r, rf)[0] ** 2).sum()
            den[g] += ((Af @ x) ** 2).sum() + ((bf * x) ** 2).sum()
    return pd.DataFrame([dict(period='test', **{f'g{g}': num[g] / den[g] for g in num}, single_stocks=sn / sd)])


def own_weekly(jid, kappa):
    """Weekly own-holdings score of a ranker (or 'base') on every held-out year it was backtested on:
    2005-2013 (extended-history folds), 2014-2017, 2018, 2019-20. Columns period, gamma, week, score."""
    parts = []
    for path, kind in ((f'{EXT_CL}/{jid}__wf.parquet', 'wf'), (f'{MAIN_CL}/{jid}__wf.parquet', 'wf'), (f'{MAIN_CL}/{jid}.parquet', 'real')):
        if not os.path.exists(path):
            continue
        cl = pd.read_parquet(path)
        if jid != 'base':
            cl = cl[cl.variant == 'ensemble'] if (cl.variant == 'ensemble').any() else cl[cl.variant.str.startswith('seed')]
        cl = cl.assign(period=cl.fold.str[1:] if kind == 'wf' else cl.split.map({'dev': '2018', 'val': '2019-20'}))
        parts.append(cl.groupby(['period', 'gamma', 'week'], as_index=False)[['U', 'dloss', 'invested', 'turnover']].mean())
    d = pd.concat(parts, ignore_index=True)
    d['score'] = d.U - kappa * d.dloss
    return d


def long_history():
    """The two registered rankers minus the baseline on own holdings over the 15.5 held-out development years,
    mean of the four investors: 2005-2013, 2014-2018, 2019-2020H1 and all of them."""
    rows = []
    for jid in (LIN, PIN, LIN_LA, PIN_LA):
        kappa = json.load(open(f'{D.JOBS}/{jid}.json'))['config'].get('kappa', 0.0)
        m = own_weekly(jid, kappa).merge(own_weekly('base', kappa), on=['period', 'gamma', 'week'], suffixes=('', '_b'))
        m['d'] = m.score - m.score_b
        early = [str(y) for y in range(2005, 2014)]
        for name, mp in (('2005-13', m[m.period.isin(early)]), ('2014-18', m[m.period.isin(['2014', '2015', '2016', '2017', '2018'])]),
                         ('2019-20', m[m.period == '2019-20']), ('all', m)):
            mp = mp.assign(t=mp.period + '_' + mp.week.astype(str).str.zfill(5))
            dg = mp.groupby('t', as_index=False).mean(numeric_only=True).sort_values('t')
            mean, lo, hi = C.block_bootstrap_diff(dg.d.to_numpy(), np.zeros(len(dg)))
            rows.append(dict(job_id=jid, kappa=kappa, period=name, n=len(dg), dCE=100 * mean, lo=100 * lo, hi=100 * hi,
                             invested=dg.invested.mean(), invested_b=dg.invested_b.mean()))
    return pd.DataFrame(rows)


def certified_levels():
    """The certified pipeline's strategies, from its own code, on our development weeks (compare_certified.py)."""
    recs = D.his_levels([])
    for rec in recs:
        rec['avg7'] = np.mean([rec[k] for k in KEYS])
    return pd.DataFrame(recs)


def rankers_vs_certified():
    """Paired differences on the shared development weeks: ours minus the certified pipeline's strategies."""
    H = pd.read_csv(D.HIS_WEEKLY)

    def his(name):
        d = H[H.strategy == name]
        return pd.DataFrame({key: d[d.goal == g].set_index('week').U for g, key in D.HIS_GOALS.items()})
    ours = {'Main baseline': 'base', 'Linear ranker': LIN, 'Pinned risk-miss rule': PIN}
    theirs = {'Certified, structure only': 'Certified, untrained (structure only)', 'Certified, trained': 'Certified ranker v2 (ours)',
              'Markowitz + deep risk': 'Markowitz + deep risk'}
    rows = []
    for an, arm in ours.items():
        a = pd.DataFrame(scores(arm, False)[0])
        for bn, name in theirs.items():
            b = his(name).loc[a.index]
            rec = dict(ours=an, versus=bn, avg7=cell(*boot(a.mean(axis=1), b.mean(axis=1))))
            rec.update({k: cell(*boot(a[k], b[k])) for k in KEYS})
            rows.append(rec)
    return pd.DataFrame(rows)


def network_runs():
    """The experiments of configs.json: parameters, and CE minus baseline (pp/yr, baseline's holdings) on the
    fitted weeks, on held-out weeks of the same years, on the later years 2014-2018 and on 2005-2018."""
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = json.load(open(f'{here}/configs.json'))
    r = pd.read_csv(f'{A}/results_full.csv').drop_duplicates('job_id')
    c = pd.read_csv(f'{A}/results_combined.csv')[['job_id', 'wf14']]
    r = r[r.job_id.isin(cfg)].merge(c, on='job_id', how='left')
    r['group'] = r.job_id.map(lambda j: cfg[j]['group'])
    cols = ['job_id', 'group', 'family', 'name', 'kappa', 'params', 'seeds', 'train', 'train_dev', 'wf', 'wf_lo', 'wf_hi', 'wf14']
    return r[cols].sort_values(['group', 'params']).rename(columns={'wf': 'later_2014_2018', 'wf_lo': 'later_lo', 'wf_hi': 'later_hi',
                                                                  'wf14': 'later_2005_2018'})


if __name__ == '__main__':
    EXTRA.update(simple_arms())
    for test in (False, True):
        tag = 'test' if test else 'dev'
        L = levels_and_diffs(test)
        L.to_csv(f'{OUT}/report_{tag}_levels.csv', index=False)
        with pd.option_context('display.width', 250, 'display.max_colwidth', 40, 'display.float_format', '{:+.1f}'.format):
            print(f'== {tag}: {len(L)} strategies, {L.n.max()} weeks')
            print(L[['label'] + KEYS + ['avg7', 'd_avg7', 'd_lo', 'd_hi']].to_string(index=False))
    primary_by_year().to_csv(f'{OUT}/report_test_primary.csv', index=False)
    risk_ratio_test().to_csv(f'{OUT}/report_test_risk_ratio.csv', index=False)
    long_history().to_csv(f'{OUT}/report_long_history.csv', index=False)
    certified_levels().to_csv(f'{OUT}/report_certified_dev.csv', index=False)
    rankers_vs_certified().to_csv(f'{OUT}/report_rankers_vs_certified.csv', index=False)
    network_runs().to_csv(f'{OUT}/report_network_runs.csv', index=False)
