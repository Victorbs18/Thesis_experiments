"""
True ACL vs the ERM-referenced estimate vs AGL, one panel per dataset (plus the noise-free estimate on
ColoredMNIST, the only dataset with known groups), and diagnostics of the slope bias.

One point per configuration (algorithm x hparam seed, mean over trials); x = probit(ID accuracy).
Slope bias decomposition (exact, OLS is linear in y):
    est_slope - true_slope = slope of  probit(est_m) - probit(true_m)  regressed on probit(ID_m)

Run from the repo root:  python analysis/acl_estimate_diagnostics.py
Writes figures/acl_true_vs_estimated.png and tables/acl_estimate_diagnostics.csv
"""
import csv

import numpy as np
from scipy.stats import spearmanr

from core.acl import agl_line, estimate_acl
from core.data import DATASETS, Dataset
from core.plotting import AQUA, BLUE, INK, MUTED, ORANGE, plt, save, style
from core.stats import fit_line, probit
from tier0_coloredmnist import DATASET as NOISE_FREE_DATASET, collect, noise_free

SHORT = {'ColoredMNIST per-trial vast (env2)': 'ColoredMNIST (test env2)',
         'RotatedMNIST per-trial (env5)': 'RotatedMNIST (test 75°)', 'ACSIncome (env9 MI)': 'ACSIncome (test MI)',
         'PACS ResNet50 (env0)': 'PACS ResNet50 (test art)', 'PACS ResNet50 (env1)': 'PACS ResNet50 (test cartoon)',
         'PACS CLIP (env0)': 'PACS CLIP (test art)', 'PACS CLIP (env1)': 'PACS CLIP (test cartoon)'}
slope = lambda x, y: np.polyfit(x, y, 1)[0]


def analyze(name):
    ds = Dataset(name)
    a = estimate_acl(ds)
    x, yt, ye = probit(a['id_acc']), probit(a['test_in']), probit(a['est'])
    err, drop = ye - yt, a['est'] - a['id_acc']                  # per-model error; predicted change ID -> test
    inside = (a['raw'] > 0) & (a['raw'] < 1)                     # estimates that were not clipped
    big, small = np.abs(drop) >= np.quantile(np.abs(drop), 0.75), np.abs(drop) <= np.quantile(np.abs(drop), 0.25)
    span = np.ptp(a['c_train'])
    beyond = max(a['c_test'] - a['c_train'].max(), a['c_train'].min() - a['c_test'], 0.0)
    agl_slope, agl_bias = agl_line(ds)
    nf = noise_free(collect(ds), a['c_test'])[0] if name == NOISE_FREE_DATASET else None
    return dict(
        name=name, n=len(ds.models), x=x, yt=yt, ye=ye, y_nf=None if nf is None else probit(nf),
        true_slope=a['true_slope'], est_slope=a['est_slope'], true_R=a['true_R'], est_R=a['est_R'],
        nf_slope=fit_line(a['id_acc'], nf)['slope'] if nf is not None else np.nan,
        agl_slope=agl_slope, agl_bias=agl_bias, bias=slope(x, err), mae=100 * a['mae'],
        n_clipped=int((~inside).sum()),
        est_slope_unclipped=slope(x[inside], ye[inside]) if inside.sum() > 2 else np.nan,
        true_slope_same=slope(x[inside], yt[inside]) if inside.sum() > 2 else np.nan,
        corr_err_drop=spearmanr(err, drop)[0], corr_err_id=spearmanr(err, x)[0],
        overshoot_big_drop=err[big].mean(), overshoot_small_drop=err[small].mean(),
        extrap=beyond / span if span > 0 else np.inf)


def draw(ax, r):
    lo = min(r['x'].min(), r['yt'].min(), r['ye'].min()) - 0.3
    hi = max(r['x'].max(), r['yt'].max(), r['ye'].max()) + 0.3
    grid = np.linspace(lo, hi, 50)
    ax.plot([lo, hi], [lo, hi], color='#b3b3b3', lw=1, ls=':', zorder=1)
    for xi, a, b in zip(r['x'], r['yt'], r['ye']):
        ax.plot([xi, xi], [a, b], color='#cfcfcf', lw=0.6, zorder=1)
    ax.scatter(r['x'], r['yt'], s=22, color=INK, edgecolors='white', linewidths=0.6, zorder=3)
    ax.scatter(r['x'], r['ye'], s=24, facecolors='white', edgecolors=BLUE, linewidths=1.4, marker='s', zorder=3)
    lines = [(r['yt'], INK, '-'), (r['ye'], BLUE, '--')]
    if r['y_nf'] is not None:
        ax.scatter(r['x'], r['y_nf'], s=22, facecolors='white', edgecolors=AQUA, linewidths=1.3, marker='^', zorder=3)
        lines.append((r['y_nf'], AQUA, ':'))
    for ys, color, ls in lines:
        b1, b0 = np.polyfit(r['x'], ys, 1)
        ax.plot(grid, b0 + b1 * grid, color=color, lw=2, ls=ls, zorder=4)
    ax.plot(grid, r['agl_bias'] + r['agl_slope'] * grid, color=ORANGE, lw=2, ls='-.', zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    nf = f"\nnoise-free  {r['nf_slope']:+.2f}" if r['y_nf'] is not None else ''
    ax.text(0.03, 0.97, f"true slope  {r['true_slope']:+.2f}\nestimated   {r['est_slope']:+.2f}{nf}\n"
            f"AGL         {r['agl_slope']:+.2f}\nerror {r['mae']:.1f} pts · n = {r['n']}",
            transform=ax.transAxes, va='top', fontsize=9, family='monospace', color=MUTED)
    style(ax, title=SHORT.get(r['name'], r['name']))


def main():
    results = [analyze(n) for n in DATASETS]
    keys = ['name', 'n', 'true_slope', 'est_slope', 'nf_slope', 'agl_slope', 'bias', 'true_R', 'est_R', 'mae',
            'n_clipped', 'est_slope_unclipped', 'true_slope_same', 'corr_err_drop', 'corr_err_id',
            'overshoot_big_drop', 'overshoot_small_drop', 'extrap']
    for r in results:
        print(f'{r["name"]:34s} true {r["true_slope"]:+.2f} est {r["est_slope"]:+.2f} AGL {r["agl_slope"]:+.2f} '
              f'| bias {r["bias"]:+.2f} clipped {r["n_clipped"]:3d} w/o clipped {r["est_slope_unclipped"]:+.2f} '
              f'(true {r["true_slope_same"]:+.2f}) | extrapolation {r["extrap"]:.2f}')
    with open('tables/acl_estimate_diagnostics.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(keys)
        w.writerows([[r[k] if isinstance(r[k], (str, int)) else round(float(r[k]), 4) for k in keys] for r in results])

    fig, axes = plt.subplots(2, 4, figsize=(19, 9.6))
    for ax, r in zip(axes.flat, results):
        draw(ax, r)
    for ax in axes[1]:
        style(ax, xlabel='probit(ID accuracy)')
    for ax in axes[:, 0]:
        style(ax, ylabel='probit(test accuracy)')
    legend = axes.flat[-1]
    legend.axis('off')
    legend.legend(handles=[
        plt.Line2D([], [], color=INK, lw=2, marker='o', markersize=6, markeredgecolor='white',
                   label='true ACL: real test accuracy (uses labels)'),
        plt.Line2D([], [], color=BLUE, lw=2, ls='--', marker='s', markersize=6, markerfacecolor='white',
                   markeredgewidth=1.4, label='estimated ACL: ERM-referenced (no labels)'),
        plt.Line2D([], [], color=AQUA, lw=2, ls=':', marker='^', markersize=6, markerfacecolor='white',
                   markeredgewidth=1.3, label='estimated, noise-free training points (ColoredMNIST only)'),
        plt.Line2D([], [], color=ORANGE, lw=2, ls='-.', label='AGL predicted ACL (Baek et al., no labels)'),
        plt.Line2D([], [], color='#cfcfcf', lw=1, label='error of one model (true to estimate)'),
        plt.Line2D([], [], color='#b3b3b3', lw=1, ls=':', label='y = x (test accuracy = ID accuracy)'),
    ], loc='upper left', frameon=False, fontsize=10)
    legend.text(0.02, 0.30, 'One point per configuration\n(algorithm × hyperparameter seed,\nmean of 3 trials).\n'
                'Slopes are least-squares lines\nin probit space.', transform=legend.transAxes, fontsize=10,
                color=MUTED, va='top')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, 'figures/acl_true_vs_estimated.png', 'Accuracy on the line: true vs ERM-referenced estimate vs AGL')


if __name__ == '__main__':
    main()
