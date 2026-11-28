"""Learning-curve figures: one PNG per training run, drawn from the per-epoch CSV saved next to it.

Colour means the data split, the same in every figure: train blue, train-dev orange, dev aqua, validation yellow.
Thin lines are single seeds, thick lines the mean over the epochs every seed reached, dots the epoch kept by
early stopping (column kept). Every split is scored by the same function at the end of every epoch, so the lines
are comparable.
"""
import os

import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

SPLITS = {'train': ('#257de0', 'train'), 'train_dev': ('#f47230', 'train-dev'), 'dev': ('#00b894', 'dev'),
          'val': ('#f2a600', 'validation')}
BATCH = '#9dc8f7'                                   # mini-batch training loss: a lighter step of the train blue
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'


def _axes(ax, title, zero=False, xlabel=True):
    ax.set_title(title, loc='left', fontsize=9.5, color=INK, pad=7)
    ax.grid(True, axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.xaxis.get_major_locator().set_params(integer=True)
    if xlabel:
        ax.set_xlabel('epoch', fontsize=8, color=INK2)
    if zero:
        ax.axhline(0, color=AXIS, lw=1.2, zorder=1)


def _lines(ax, df, col, end_labels=False):
    """df: long table with seed, epoch, split, kept and col."""
    ends, best = {}, df[df.kept].groupby('seed').epoch.first().to_dict()
    for s, (color, label) in SPLITS.items():
        piv = df[df.split == s].pivot(index='epoch', columns='seed', values=col)
        if piv.empty or piv.isna().all().all():
            continue
        many = piv.shape[1] > 1
        for seed in piv.columns:
            y = piv[seed].dropna()
            ax.plot(y.index, y.values, color=color, lw=0.8 if many else 2, alpha=0.4 if many else 1,
                    solid_capstyle='round', solid_joinstyle='round', zorder=2)
            if best.get(seed) in y.index:
                ax.plot(best[seed], y[best[seed]], 'o', ms=6, mfc=color, mec='white', mew=1.5, zorder=4)
        mean = piv.dropna().mean(1)
        if many:
            ax.plot(mean.index, mean.values, color=color, lw=2, solid_capstyle='round', solid_joinstyle='round',
                    zorder=3)
        ends[label] = (mean.index[-1], mean.values[-1])
    if end_labels and len(ends) > 1:                # label line ends only where they do not collide
        lo, hi = ax.get_ylim()
        ys = sorted(v[1] for v in ends.values())
        if min(b - a for a, b in zip(ys, ys[1:])) > 0.05 * (hi - lo):
            for label, (x, y) in ends.items():
                ax.annotate(label, (x, y), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8,
                            color=INK2)
            ax.margins(x=0.16)


def _legend(fig, df, extra=(), y=0.955):
    keys = [Line2D([], [], color=c, lw=2, label=lab) for s, (c, lab) in SPLITS.items() if (df.split == s).any()]
    keys += list(extra)
    if df.seed.nunique() > 1:
        keys += [Line2D([], [], color=INK2, lw=0.8, alpha=0.6, label='one seed'),
                 Line2D([], [], color=INK2, lw=2, label='mean of seeds')]
    keys.append(Line2D([], [], color=INK2, marker='o', ms=6, mec='white', mew=1.5, lw=0, label='epoch kept'))
    fig.legend(handles=keys, loc='upper left', bbox_to_anchor=(0.008, y), ncol=len(keys), frameon=False,
               fontsize=8.5, labelcolor=INK2, handlelength=1.8, columnspacing=1.6)


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def ranker_figure(df, path, title, gammas, cap, subtitle=''):
    """df: per-epoch rows of ranker.py (seed, epoch, split, loss, batch_loss, dCE, dCE_g*, d_ret, d_pen, d_cost,
    maxw, d_invested). All money columns are in % per year."""
    fig = plt.figure(figsize=(15, 10.9))
    gs = fig.add_gridspec(3, 20, left=0.045, right=0.985, top=0.868, bottom=0.053, hspace=0.42, wspace=3.2)
    fig.suptitle(title, x=0.012, y=0.988, ha='left', fontsize=13, color=INK)
    fig.text(0.012, 0.952, subtitle, fontsize=9.5, color=INK2)

    ax = fig.add_subplot(gs[0, :10])
    b = df[(df.split == 'train') & df.batch_loss.notna()]
    for seed, d in b.groupby('seed'):
        ax.plot(d.epoch, d.batch_loss, color=BATCH, lw=1, zorder=1)
    _lines(ax, df, 'loss', end_labels=True)
    _axes(ax, 'Loss: minus the certainty-equivalent return, mean of the investors, %/yr (epoch 0 is the baseline)')
    ax = fig.add_subplot(gs[0, 10:])
    _lines(ax, df, 'dCE', end_labels=True)
    _axes(ax, 'Certainty-equivalent return minus baseline, pp/yr (above 0: better than the baseline)', zero=True)

    first = None
    for k, g in enumerate(gammas):
        ax = fig.add_subplot(gs[1, 5 * k:5 * k + 5], sharey=first)
        first = first or ax
        _lines(ax, df, f'dCE_g{g}')
        _axes(ax, ('Minus baseline by investor, pp/yr:   ' if k == 0 else '') + f'γ = {g}', zero=True)

    panels = [('d_ret', 'Return minus baseline, pp/yr', True),
              ('d_pen', 'Risk penalty minus baseline, pp/yr', True),
              ('d_cost', 'Trading cost minus baseline, pp/yr', True),
              ('maxw', 'Largest position, mean over weeks', False),
              ('d_invested', 'Share in stocks minus baseline', True)]
    for k, (col, name, zero) in enumerate(panels):
        ax = fig.add_subplot(gs[2, 4 * k:4 * k + 4])
        _lines(ax, df, col)
        _axes(ax, name, zero=zero)
        if col in ('maxw', 'd_invested'):
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        if col == 'maxw':
            ax.axhline(cap, color=INK2, lw=1, zorder=1)
            ax.annotate(f'{cap:.0%} cap', (0, cap), xytext=(2, 3), textcoords='offset points', fontsize=8, color=INK2)
        lo, hi = ax.get_ylim()
        if hi - lo < 0.02 and col == 'd_invested':          # identical to the baseline: show a flat zero, not noise
            ax.set_ylim(-0.02, 0.02)
    _legend(fig, df, [Line2D([], [], color=BATCH, lw=1, label='train, mean of mini-batches')], y=0.94)
    _save(fig, path)


def forecaster_figure(df, path, title, loss_title, metrics):
    """df: per-epoch rows of forecaster.py (seed, epoch, split, loss, batch_loss, metric columns).
    metrics: [(column, panel title)]."""
    n = 1 + len(metrics)
    fig = plt.figure(figsize=(5.2 * n, 4.6))
    gs = fig.add_gridspec(1, n, left=0.06 / n * 2, right=0.985, top=0.76, bottom=0.12, wspace=0.22)
    fig.suptitle(title, x=0.012, y=0.975, ha='left', fontsize=12, color=INK)
    ax = fig.add_subplot(gs[0, 0])
    b = df[(df.split == 'train') & df.batch_loss.notna()]
    for seed, d in b.groupby('seed'):
        ax.plot(d.epoch, d.batch_loss, color=BATCH, lw=1, zorder=1)
    _lines(ax, df, 'loss', end_labels=True)
    _axes(ax, loss_title)
    for k, (col, name) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, k + 1])
        _lines(ax, df, col, end_labels=True)
        _axes(ax, name)
    _legend(fig, df, [Line2D([], [], color=BATCH, lw=1, label='train, mean of mini-batches (dropout on)')], y=0.915)
    _save(fig, path)


def ablation_figure(frames, path, title, col='dCE', ncols=4, zero=True):
    """frames: {panel title: per-epoch rows of one configuration, all seeds}. One panel per configuration on a
    common y-axis: column col by split. The y-range is set by the held-out splits; where the train line leaves
    it, the panel says where it ends."""
    held = pd.concat([d[d.split != 'train'].groupby(['split', 'epoch'])[col].mean() for d in frames.values()])
    lo, hi = held.min(), held.max()
    lo, hi = lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo)
    nrows = -(-len(frames) // ncols)
    height = 3.0 * nrows + 1.0
    fig = plt.figure(figsize=(3.9 * ncols, height))
    gs = fig.add_gridspec(nrows, ncols, left=0.14 / ncols, right=0.99, top=1 - 1.25 / height, bottom=0.55 / height,
                          hspace=0.42, wspace=0.16)
    fig.suptitle(title, x=0.012, y=1 - 0.22 / height, ha='left', fontsize=13, color=INK)
    for k, (label, d) in enumerate(frames.items()):
        ax = fig.add_subplot(gs[k // ncols, k % ncols])
        _lines(ax, d, col)
        _axes(ax, label, zero=zero, xlabel=k + ncols >= len(frames))
        ax.set_ylim(lo, hi)
        end = d[d.split == 'train'].groupby('epoch')[col].mean().dropna().iloc[-1]
        if not lo <= end <= hi:
            ax.annotate(f'train ends at {end:+.2f}', (0.03, 0.92 if end > hi else 0.04), xycoords='axes fraction',
                        fontsize=8, color=INK2)
    _legend(fig, next(iter(frames.values())), y=1 - 0.48 / height)
    _save(fig, path)
