"""Figures 7-9 of final_report.md (the rankers' section), in the style of figures 1-6.

    .venv/bin/python src/experiments/report_numbers.py     # the tables these figures read
    .venv/bin/python src/experiments/make_figures.py       # writes figures/fig7..fig9
Reads data/processed/results/report_*.csv only. Colours follow the entity across the whole report: figures
1-6 use blue for the Markowitz baseline, orange for the certified structure, aqua for the trained certified
policy and yellow for DeepPPP; the two rankers take the next two slots of the same palette.
"""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUM, OUT = 'data/processed/results', 'figures'
LIN, PIN = 'ref.linexpo.f4ceb006', 'robust.pivot_m13_miss26_s3.79545883'
LIN_LA, PIN_LA = 'ref.linexpo_la.40307b1a', 'robust.pivot_m13m26_la_s3.5dbe61aa'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, CASH = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#666666'
INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
KEYS = ['g3', 'g5', 'g9', 'g18', 'g26', 'g35', 'g9_la']
TICKS = ['3', '5*', '9', '18', '26*', '35', '9, loss-\naverse']

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED,
    'axes.edgecolor': AXIS, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'legend.frameon': False, 'figure.dpi': 200, 'savefig.bbox': 'tight',
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/{name}')
    plt.close(fig)
    print('wrote', f'{OUT}/{name}')


def fig_differences():
    """The two pre-registered rankers minus the main baseline, mean of the four investors, with 95% intervals:
    the 15.5 development years and the test years, standard and loss-averse investors."""
    h = pd.read_csv(f'{NUM}/report_long_history.csv')
    h = h[h.period == 'all'].set_index('job_id')
    t = pd.read_csv(f'{NUM}/report_test_primary.csv').set_index(['investors', 'strategy'])
    rows = [('Development 2005-2020,\nstandard investors', h.loc[LIN], h.loc[PIN], 'dCE'),
            ('Development 2005-2020,\nloss-averse investors', h.loc[LIN_LA], h.loc[PIN_LA], 'dCE'),
            ('Test 2021-2023,\nstandard investors', t.loc[('standard', 'linear ranker')], t.loc[('standard', 'pinned risk-miss rule')], 'd'),
            ('Test 2021-2023,\nloss-averse investors', t.loc[('loss-averse', 'linear ranker')], t.loc[('loss-averse', 'pinned risk-miss rule')], 'd')]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (_, lin, pin, col) in enumerate(rows):
        for off, r, color, label in ((0.16, pin, MAGENTA, 'Pinned risk-miss rule'), (-0.16, lin, GREEN, 'Linear ranker')):
            y = len(rows) - 1 - i + off
            ax.plot([r['lo'], r['hi']], [y, y], color=color, lw=2, solid_capstyle='round')
            ax.plot(r[col], y, 'o', color=color, ms=7, mec='white', mew=1.5, label=label if i == 0 else None)
            ax.annotate(f'{r[col]:+.1f}', (r['hi'], y), xytext=(6, 0), textcoords='offset points', va='center',
                        fontsize=9, color=INK)
    ax.axvline(0, color=AXIS, lw=1.2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.tick_params(axis='y', colors=INK, length=0)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Difference in average CE against the main Markowitz baseline, % per year (95% interval)')
    ax.set_title('The rankers against the baseline they correct')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, 'fig7_rankers_differences.png')


def fig_capacity():
    """Gain over the baseline against the size of the stock-mix network: training weeks, held-out weeks of the
    training years, the later years 2014-2018 and, when the backtests exist, the test years."""
    r = pd.read_csv(f'{NUM}/report_network_runs.csv')
    r = r[(r.family == 'optim') & (r.kappa == 0) & (r.name.str.fullmatch(r'mlp_w\d+_d2_last') | (r.name == 'linear_last60'))]
    r = r.sort_values('params')
    x = r.params.to_numpy()
    series = [('Training weeks', r.train.to_numpy(), BLUE), ('Held-out weeks of the training years', r.train_dev.to_numpy(), ORANGE),
              ('Later years, 2014-2018', r.later_2014_2018.to_numpy(), AQUA)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for label, y, color in series:
        ax.plot(x, y, color=color, lw=2, marker='o', ms=5, mec='white', mew=1, label=label)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xscale('log')
    ax.set_xticks([15, 100, 1000, 10000, 70000], ['15\n(linear)', '100', '1,000', '10,000', '70,000'])
    ax.minorticks_off()
    ax.annotate(f'{series[0][1][-1]:+.0f}', (x[-1], series[0][1][-1]), xytext=(6, 0), textcoords='offset points',
                va='center', fontsize=9)
    ax.annotate(f'{series[2][1][-1]:+.1f}', (x[-1], series[2][1][-1]), xytext=(6, 0), textcoords='offset points',
                va='center', fontsize=9)
    ax.set_xlabel('Parameters of the stock-mix network (two hidden layers; log scale)')
    ax.set_ylabel('CE gain over the baseline, % per year')
    ax.set_title('Bigger networks fit the training weeks and lose afterwards')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper left', fontsize=8)
    save(fig, 'fig8_capacity.png')


def _by_gamma(ax, x, y, color, label):
    ax.plot(x[:-1], y[:-1], color=color, lw=2, marker='o', ms=5, mec='white', mew=1, label=label)
    ax.plot(x[-1:], y[-1:], color=color, lw=0, marker='o', ms=6, mec='white', mew=1)


def fig_by_investor():
    dev = pd.read_csv(f'{NUM}/report_dev_levels.csv').set_index('arm')
    test = pd.read_csv(f'{NUM}/report_test_levels.csv').set_index('arm')
    his = pd.read_csv(f'{NUM}/report_certified_dev.csv').set_index('arm')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = list(range(len(KEYS)))
    panels = [(axes[0], dev, 'Development 2015-2020, the same 281 weeks', True), (axes[1], test, 'Test 2021-2023', False)]
    for ax, L, title, with_his in panels:
        ax.axhline(L.loc['cash', 'g9'], color=CASH, lw=1.5, ls='--', label='All cash')
        _by_gamma(ax, x, L.loc['base', KEYS].to_numpy(float), BLUE, 'Main Markowitz baseline')
        if with_his:
            _by_gamma(ax, x, his.loc['certified:Certified, untrained (structure only)', KEYS].to_numpy(float), ORANGE,
                      'Certified policy, structure only')
        _by_gamma(ax, x, L.loc[LIN, KEYS].to_numpy(float), GREEN, 'Linear ranker')
        _by_gamma(ax, x, L.loc[PIN, KEYS].to_numpy(float), MAGENTA, 'Pinned risk-miss rule')
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(x, TICKS)
        ax.set_xlabel('Risk aversion gamma (* never trained on)')
        ax.set_title(title)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('CE, % per year')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, 'fig9_rankers_by_investor.png')


if __name__ == '__main__':
    fig_differences()
    fig_capacity()
    fig_by_investor()
