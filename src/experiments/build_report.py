"""final_report.md = the certified pipeline's report (branch dv/experiments, cs230-dv/final_report.md), word for
word, plus the rankers of this branch: a new section 10, a few added bullets, and its sections 10-13 renumbered
11-14.

    .venv/bin/python src/experiments/report_numbers.py
    .venv/bin/python src/experiments/make_figures.py
    .venv/bin/python src/experiments/build_report.py        # writes final_report.md, checks what changed
Every table of section 10 is filled from data/processed/results/report_*.csv; figures 1-6 are copied from that
branch (git archive origin/dv/experiments cs230-dv/figures). The script ends by listing every line of the
original text that differs in the output.
"""
import difflib
import os
import subprocess
import sys

import pandas as pd

NUM = 'data/processed/results'
LIN, PIN = 'ref.linexpo.f4ceb006', 'robust.pivot_m13_miss26_s3.79545883'
KEYS = ['g3', 'g5', 'g9', 'g18', 'g26', 'g35', 'g9_la']


def f1(v):
    return '' if v is None or pd.isna(v) else f'{v:+.1f}'


def ci(r, m='d_avg7', lo='d_lo', hi='d_hi'):
    return '' if pd.isna(r.get(m)) else f'{r[m]:+.1f} [{r[lo]:+.1f}, {r[hi]:+.1f}]'


# ------------------------------------------------------------------ tables

def table_arch(dev, test):
    rows = [('base', 'Main baseline, no ranker', '0'),
            (LIN, 'Linear mix + two-number exposure rule (the "linear ranker")', '15'),
            ('optim.mlp_w64_d2_last.90d7a560', 'MLP, 2 layers of 64, trained to the end', '5,059'),
            ('optim.resmlp_w64_d4_last.5da06247', 'Residual MLP, 4 blocks of 64, trained to the end', '34,819'),
            ('seq.tf16.c0176bcf', 'Transformer reading each stock\'s 60 days', '3,632'),
            ('variance.res64x4_zn2.32c0e8d7', 'Residual MLP, 4 blocks of 64, with input noise', '34,819')]
    out = ['| Ranker | Parameters | Development: average CE | Development: minus baseline | Test: minus baseline |',
           '|---|---|---|---|---|']
    for arm, label, params in rows:
        d = dev.loc[arm]
        t = test.loc[arm] if arm in test.index else {}
        out.append(f"| {label} | {params} | {f1(d.avg7)} | {'' if arm == 'base' else ci(d)} | "
                   f"{'' if arm == 'base' or not len(t) else ci(t)} |")
    return '\n'.join(out)


def table_dev(dev, his):
    rows = [(dev.loc['cash'], 'All cash'), (his.loc['certified:Markowitz + deep risk'], 'Markowitz + deep risk (section 4.2)'),
            (dev.loc['base'], 'Main baseline (Markowitz + GRU risk forecast)'),
            (his.loc['certified:Certified, untrained (structure only)'], 'Certified policy, structure only'),
            (his.loc['certified:Certified ranker v2 (ours)'], 'Certified policy, trained'),
            (dev.loc[LIN], 'Linear ranker'), (dev.loc[PIN], '**Pinned risk-miss rule**')]
    out = ['| Strategy | gamma = 3 | 5 | 9 | 18 | 26 | 35 | 9, loss-averse | Average |', '|---|---|---|---|---|---|---|---|---|']
    for r, label in rows:
        out.append(f'| {label} | ' + ' | '.join(f1(float(r[k])) for k in KEYS) + f' | {f1(float(r.avg7))} |')
    return '\n'.join(out)


def table_primary(p):
    out = ['| Investors | Strategy | CE | Minus baseline | 2021 | 2022 | 2023 | Share in stocks |', '|---|---|---|---|---|---|---|---|']
    for _, r in p.iterrows():
        base = r.strategy == 'main baseline'
        name = {'main baseline': 'Main baseline', 'linear ranker': 'Linear ranker',
                'pinned risk-miss rule': '**Pinned risk-miss rule**'}[r.strategy]
        diff = '' if base else (f'**{r.d:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]**' if r.strategy.startswith('pinned')
                                else f'{r.d:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]')
        yrs = [f1(r[f'ce{y}']) if base else f1(r[f'd{y}']) for y in (2021, 2022, 2023)]
        out.append(f"| {r.investors.capitalize()} | {name} | {f1(r.ce)} | {diff} | " + ' | '.join(yrs) + f' | {r.invested:.0f}% |')
    return '\n'.join(out)


def sizes_sentence():
    """One sentence on the EXPERIMENTS.md section 5 networks on the test years (testrun_first_rankers.py)."""
    import textwrap
    t = pd.read_csv(f'{NUM}/report_first_rankers_test.csv').set_index('model')
    g = lambda m: f"{t.loc[m, 'd']:+.1f}"
    abl = t[(t.section == 5) & (t.kappa == 0)]
    rho = abl.val_d.corr(abl.d, method='spearman')
    return textwrap.fill(
        'The same ordering held on the test years. For the plain stock-mix networks of our first ablation (three '
        f"seeds, 30 epochs, no exposure rule) the gain over the baseline was {g('Linear mix')} %/yr for the linear model, "
        f"{g('MLP 2 layers of 64')} for two layers of 64 and {g('Residual MLP, 4 blocks of 64')} for the residual network, and across the "
        f'{len(abl)} variants of that ablation the test ranking follows the validation ranking (rank correlation {rho:.2f}).', 110)


# ------------------------------------------------------------------ his text and the insertions

def his_report():
    return subprocess.run(['git', 'show', 'origin/dv/experiments:cs230-dv/final_report.md'], capture_output=True,
                          text=True, check=True).stdout


def once(text, anchor):
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:70])
    return anchor


def insert_after(text, anchor, new):
    return text.replace(once(text, anchor), anchor + new)


def insert_before(text, anchor, new):
    return text.replace(once(text, anchor), new + anchor)


def build():
    dev = pd.read_csv(f'{NUM}/report_dev_levels.csv').set_index('arm')
    test = pd.read_csv(f'{NUM}/report_test_levels.csv').set_index('arm')
    his = pd.read_csv(f'{NUM}/report_certified_dev.csv').set_index('arm')
    prim = pd.read_csv(f'{NUM}/report_test_primary.csv')
    rr = pd.read_csv(f'{NUM}/report_test_risk_ratio.csv').iloc[0]
    vs = pd.read_csv(f'{NUM}/report_rankers_vs_certified.csv')
    pin_vs = vs[(vs.ours == 'Pinned risk-miss rule') & (vs.versus == 'Certified, structure only')].avg7.iloc[0]
    tp = test.loc[PIN]
    sec10 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report_section10.md')).read()
    fill = {
        '@@T_ARCH@@': table_arch(dev, test), '@@T_DEV@@': table_dev(dev, his), '@@T_PRIMARY@@': table_primary(prim),
        '@@RISK_TEST@@': f"| Test 2021-2023 | {rr.g3:.2f} | {rr.g9:.2f} | {rr.g18:.2f} | {rr.g35:.2f} | {rr.single_stocks:.2f} |",
        '@@PIN_VS_STRUCTURE@@': pin_vs,
        '@@UNSEEN@@': f"{ci(tp, 'd_g5', 'd_g5_lo', 'd_g5_hi')} and {ci(tp, 'd_g26', 'd_g26_lo', 'd_g26_hi')}",
        '@@CASH_TEST@@': f1(float(test.loc['cash', 'avg7'])),
        '@@SIZES_SENTENCE@@': sizes_sentence(),
        '@@OPP_TEST@@': ci(test.loc['dvopp']),
    }
    for k, v in fill.items():
        assert k in sec10, k
        sec10 = sec10.replace(k, v)
    assert '@@' not in sec10, sec10[sec10.index('@@'):][:40]

    his_text = his_report()
    t = his_text
    # 1. the box at the top
    t = insert_after(t, '> Where the two disagree, the test is the one to trust.\n', (
        '>\n> **Section 10 is a second line of work** on the same data, investors and score: small learned *rankers*\n'
        '> that correct a Markowitz baseline, built in the project\'s other pipeline. Where that pipeline measures\n'
        '> something differently, section 10.1 says so. In sections 1 to 9, "ours" always means the certified policy.\n'))
    # 2. summary
    t = insert_after(t, '    only fall with caution) that gives three guarantees by construction.\n', (
        '  - a second, simpler family of policies (section 10): a small network that takes each investor\'s\n'
        '    Markowitz portfolio and corrects it. We used it to ask whether the architecture of the policy matters,\n'
        '    and tried many variants of it.\n'))
    t = insert_after(t, '  - The large gains reported in stage 1 did not survive a corrected protocol and fair baselines.\n', (
        '  - **The second family of policies points the same way (section 10).** No architecture was reliably better\n'
        '    than a correction with 15 parameters; larger networks fit the training weeks better and did worse\n'
        '    afterwards. What helped\n'
        '    was a rule with three learned numbers that invests less when the Markowitz baseline has recently run more\n'
        f'    risk than it forecast. On the test years, registered in advance, it scored {prim[(prim.investors == "standard") & prim.strategy.str.startswith("pinned")].d.iloc[0]:+.1f} %/yr\n'
        f'    [{prim[(prim.investors == "standard") & prim.strategy.str.startswith("pinned")].lo.iloc[0]:+.1f}, {prim[(prim.investors == "standard") & prim.strategy.str.startswith("pinned")].hi.iloc[0]:+.1f}] over that baseline for standard investors and '
        f'{prim[(prim.investors == "loss-averse") & prim.strategy.str.startswith("pinned")].d.iloc[0]:+.1f} [{prim[(prim.investors == "loss-averse") & prim.strategy.str.startswith("pinned")].lo.iloc[0]:+.1f}, {prim[(prim.investors == "loss-averse") & prim.strategy.str.startswith("pinned")].hi.iloc[0]:+.1f}]\n'
        '    for loss-averse ones. Like everything else here, it lost to cash.\n'))
    # 3. the new section, and his last four sections one number later
    t = insert_before(t, '## 10. What worked\n', sec10.rstrip('\n') + '\n\n')
    for old, new in (('## 10. What worked\n', '## 11. What worked\n'), ('## 11. What did not work\n', '## 12. What did not work\n'),
                     ('### 11.1 Threats to validity\n', '### 12.1 Threats to validity\n'),
                     ('## 12. Open items\n', '## 13. Open items\n'), ('## 13. Conclusion\n', '## 14. Conclusion\n')):
        t = t.replace(once(t, old), new)
    # 4. what worked / what did not
    t = insert_after(t, '- **A stricter evaluation.** Yearly retraining, fair baselines, look-ahead tests, and a test period run once\n'
                        '  against a comparison fixed in advance.\n', (
        '- **Investing less when the baseline has been wrong about risk (section 10).** A three-number rule on top of\n'
        '  Markowitz was ahead of it on the test years in the registered comparison, significantly so for loss-averse\n'
        '  investors, and over 15.5 development years for the same investors.\n'))
    t = insert_after(t, '- **Bigger policy networks, consistency by penalty, a scalar trade gate, early stopping on one year.** All\n'
                        '  dropped (section 5).\n', (
        '- **Any architecture for the rankers of section 10.** Width, depth, residual blocks, attention across stocks\n'
        '  and sequence encoders all tied with or lost to a linear correction. The problem is variance and the change\n'
        '  from one period to the next, not a lack of capacity.\n'
        '- **A gain from the rankers for standard investors.** Positive in development and on the test years, and\n'
        '  not significant in either.\n'))
    # 5. threats, open items
    t = insert_after(t, '| DeepPPP is our reimplementation, on weekly data; the paper uses monthly | Stated; both the published form and a version with cash are reported |\n', (
        '| The rankers of section 10 were chosen after trying many configurations on the development years | A search-wide test on those years (section 10.4); only two rankers went to the test years, named in advance |\n'
        '| The rankers\' test run came after the test results of section 9 were known | Their list was fixed four days earlier and not changed; stated in section 10.4 |\n'
        '| Section 10 uses the other pipeline\'s backtest: fixed 5-day holding periods, with one day counted twice in holiday weeks | It applies to both sides of every difference there; the same Markowitz strategy scored both ways differs by 0.2 %/yr on average (section 10.1) |\n'))
    t = t.replace(once(t, '| Teammate\'s smaller network, run in this pipeline | A size ablation on equal terms |\n'),
                  '| The rankers of section 10 run inside this pipeline, and both families on identical test weeks | A comparison of the two families on equal terms; so far it exists only for the development years (section 10.4) |\n')
    # 6. conclusion
    t = insert_before(t, 'So the contribution is a guarantee and an honest evaluation, not a return: goal consistency by construction,\n', (
        'The second family of policies (section 10) got to the same place from the other side. We started from a\n'
        'Markowitz portfolio and let networks of every shape try to improve it; none did better than a linear\n'
        'correction, and the only thing that reliably helped was a small rule about how much to invest. On the test\n'
        'years that rule and the trained certified policy did the same thing, hold less stock when the mix was\n'
        'losing, and were ahead of their Markowitz baselines by a similar margin. Two pipelines, written separately,\n'
        'agree on where the gain is and on how small it is.\n\n'))
    # 7. references
    t = insert_after(t, '- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. arXiv:1908.10063.\n',
                     '- Bishop, C. (1995). Training with Noise is Equivalent to Tikhonov Regularization. Neural Computation 7(1).\n')
    t = insert_after(t, '- Merton, R. (1969). Lifetime Portfolio Selection under Uncertainty: The Continuous-Time Case. Review of\n'
                        '  Economics and Statistics 51(3).\n',
                     '- Moreira, A. and Muir, T. (2017). Volatility-Managed Portfolios. Journal of Finance 72(4).\n')
    t = insert_after(t, '- Waudby-Smith, I. and Ramdas, A. (2024). Estimating Means of Bounded Random Variables by Betting. Journal of\n'
                        '  the Royal Statistical Society B 86(1).\n',
                     '- White, H. (2000). A Reality Check for Data Snooping. Econometrica 68(5).\n')
    open('final_report.md', 'w').write(t)

    # what changed in his text: removed or altered lines only (additions are ours by construction)
    changed = [l[2:] for l in difflib.ndiff(his_text.splitlines(), t.splitlines()) if l.startswith('- ')]
    print(f'final_report.md: {len(t.splitlines())} lines (his: {len(his_text.splitlines())}); section 10: {len(sec10.splitlines())} lines')
    print(f'lines of his text that changed: {len(changed)}')
    for l in changed:
        print('   ', l[:110])
    for fig in ('fig7_rankers_differences.png', 'fig8_capacity.png', 'fig9_rankers_by_investor.png'):
        print('figure', fig, 'ok' if os.path.exists(f'figures/{fig}') else 'MISSING')
    return 0


if __name__ == '__main__':
    sys.exit(build())
