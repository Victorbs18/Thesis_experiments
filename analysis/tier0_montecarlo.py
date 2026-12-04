"""
Tier 0 Monte Carlo on the real ColoredMNIST models (no retraining): how the ERM-referenced ACL estimate
depends on the TRAINING envs it is given - the gap between them, their size, and their number.

Built from group MEANS, every virtual training env lies on the same line and the estimate never changes
(tier0_coloredmnist.py, 'noise-free'); gap, size and number only matter through sampling noise. So each
virtual env here is a random draw of n images: round(q*n) 'agree' and the rest 'conflict', with replacement.

  pool (virtual training envs) : held-out images of env0 and env1 + the test env's 80% IN split
  grading + test position      : the test env's 20% OUT split only (never in the pool), reweighted to p
  per replicate                : per trial, draw every virtual env from that trial's pool (same images for all
                                 models), average accuracies and c over trials, extrapolate (core.acl), and
                                 fit the probit ACL against the models' real ID accuracy
  limit                        : infinitely large envs (pool group means)

The models are always those trained on p = 0.9 / 0.8: this tests the estimator's statistics, not how other
training envs would change the trained models (that needs retraining).

Run from the repo root:  python analysis/tier0_montecarlo.py
Writes figures/tier0_montecarlo.png and tables/tier0_montecarlo.csv
"""
import csv

import numpy as np

from core.acl import extrapolate
from core.data import Dataset
from core.plotting import AQUA, BLUE, RED, plt, save, style
from core.stats import fit_line
from tier0_coloredmnist import DATASET, image_table

N_REAL = 4667                       # held-out images per real training env (20% of 70000 / 3)
REPS = 300
P_EVAL = [0.1, 0.4]                 # the real test env; a point closer to the sign change (true ~ -0.25)
SEED = 0
SETTINGS = (   # (knob, label, training q's, images per env)
    [('gap', f'0.9 / {q}', [0.9, q], N_REAL) for q in (0.89, 0.87, 0.85, 0.8, 0.7, 0.6, 0.5)] +
    [('size', f'{n}', [0.9, 0.8], n) for n in (500, 1000, 2000, N_REAL, 10000, 20000, 50000)] +
    [('number', f'{j}', list(np.linspace(0.9, 0.8, j)), N_REAL) for j in (2, 3, 5, 10)] +
    [('number_same_total', f'{j}', list(np.linspace(0.9, 0.8, j)), 2 * N_REAL // j) for j in (2, 3, 5, 10)]
)


def collect(ds):
    pools, test = [], []
    for t in ds.trials:
        parts = [image_table(ds, t, e, s)[:3] for e, s in ((0, 'out'), (1, 'out'), (ds.test_env, 'in'))]
        correct = np.concatenate([p[0] for p in parts], axis=1).astype(np.float32)
        dis = np.concatenate([p[1] for p in parts]).astype(np.float32)
        agree = np.concatenate([p[2] for p in parts])
        pools.append(dict(CA=correct[:, agree], CC=correct[:, ~agree], DA=dis[agree], DC=dis[~agree]))
        correct, dis, agree, _ = image_table(ds, t, ds.test_env)
        test.append(dict(acc_a=correct[:, agree].mean(1), acc_c=correct[:, ~agree].mean(1),
                         c_a=dis[agree].mean(), c_c=dis[~agree].mean()))
    avg = lambda k: np.mean([d[k] for d in test], axis=0)
    print('pool sizes per trial (agree / conflict):', [(p['DA'].size, p['DC'].size) for p in pools])
    return dict(id_acc=np.array([m['id_acc'] for m in ds.models]), pools=pools,
                acc_a=avg('acc_a'), acc_c=avg('acc_c'), c_a=avg('c_a'), c_c=avg('c_c'))


def draw_env(rng, pool, q, n):
    """One virtual env of n images, fraction q agree: per-model accuracy and pool disagreement c."""
    na = int(round(q * n))
    wa = rng.multinomial(na, np.full(pool['DA'].size, 1 / pool['DA'].size)).astype(np.float32)
    wc = rng.multinomial(n - na, np.full(pool['DC'].size, 1 / pool['DC'].size)).astype(np.float32)
    return (pool['CA'] @ wa + pool['CC'] @ wc) / n, (pool['DA'] @ wa + pool['DC'] @ wc) / n


def distance(c, c_test):
    """How far c_test lies from the training envs, in units of their spread."""
    return (c_test - c.mean()) / np.sqrt(np.mean((c - c.mean()) ** 2))


def run(d):
    rng = np.random.default_rng(SEED)
    truth = {p: fit_line(d['id_acc'], p * d['acc_a'] + (1 - p) * d['acc_c'])['slope'] for p in P_EVAL}
    c_test = {p: p * d['c_a'] + (1 - p) * d['c_c'] for p in P_EVAL}
    lim_acc = np.stack([np.mean([q * p['CA'].mean(1) + (1 - q) * p['CC'].mean(1) for p in d['pools']], axis=0)
                        for q in (0.9, 0.8)], axis=1)
    lim_c = np.array([np.mean([q * p['DA'].mean() + (1 - q) * p['DC'].mean() for p in d['pools']]) for q in (0.9, 0.8)])
    limit = {p: fit_line(d['id_acc'], extrapolate(lim_acc, lim_c, c_test[p])[0])['slope'] - truth[p] for p in P_EVAL}
    print('true slopes:', {p: round(s, 2) for p, s in truth.items()}, '| limit error:',
          {p: round(e, 3) for p, e in limit.items()})

    rows = []
    for knob, label, qs, n in SETTINGS:
        errs, ks = {p: [] for p in P_EVAL}, []
        for _ in range(REPS):
            draws = [[draw_env(rng, pool, q, n) for q in qs] for pool in d['pools']]
            acc = np.mean([np.stack([a for a, _ in tr], axis=1) for tr in draws], axis=0)    # (models, envs)
            c = np.mean([np.array([ci for _, ci in tr]) for tr in draws], axis=0)
            for p in P_EVAL:
                errs[p].append(fit_line(d['id_acc'], extrapolate(acc, c, c_test[p])[0])['slope'] - truth[p])
            ks.append(distance(c, c_test[P_EVAL[0]]))
        row = dict(knob=knob, setting=label, n_per_env=n, n_envs=len(qs), median_k=float(np.median(ks)))
        for p in P_EVAL:
            e = np.array(errs[p])
            row.update({f'err_med_p{p}': np.median(e), f'err_q10_p{p}': np.quantile(e, 0.1),
                        f'err_q90_p{p}': np.quantile(e, 0.9), f'err_mean_p{p}': e.mean(),
                        f'sign_ok_p{p}': np.mean((e + truth[p] < 0) == (truth[p] < 0)),
                        f'within_0.2_p{p}': np.mean(np.abs(e) < 0.2)})
        rows.append(row)
        print(f'{knob:18s} {label:>10s} n={n:6d} | distance {row["median_k"]:6.1f} | p=0.1 err '
              f'{row["err_med_p0.1"]:+.2f} [{row["err_q10_p0.1"]:+.2f}, {row["err_q90_p0.1"]:+.2f}] '
              f'|err|<0.2 {100 * row["within_0.2_p0.1"]:3.0f}% | p=0.4 sign ok {100 * row["sign_ok_p0.4"]:3.0f}%')
    return rows, limit


def plot(rows, limit):
    panels = [('gap', 'Gap between training envs', 'second training env q (first fixed at 0.9)'),
              ('size', 'Size of training envs', 'images per training env (log)'),
              ('number', 'Number of training envs', 'number of training envs spread over q = 0.8–0.9')]
    xval = {'gap': lambda r: float(r['setting'].split('/')[1]), 'size': lambda r: r['n_per_env'],
            'number': lambda r: r['n_envs']}
    real = {'gap': 0.8, 'size': N_REAL, 'number': 2}
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for col, (knob, title, xlabel) in enumerate(panels):
        sel = [r for r in rows if r['knob'] == knob]
        x = [xval[knob](r) for r in sel]
        for row_i, p in enumerate(P_EVAL):
            ax = axes[row_i, col]
            ax.fill_between(x, [r[f'err_q10_p{p}'] for r in sel], [r[f'err_q90_p{p}'] for r in sel],
                            color=BLUE, alpha=0.15, lw=0, label='10–90% of 300 draws')
            ax.plot(x, [r[f'err_med_p{p}'] for r in sel], '-s', color=BLUE, lw=2, markersize=6,
                    markerfacecolor='white', markeredgewidth=1.4, label='median slope error')
            if knob == 'number':
                same = [r for r in rows if r['knob'] == 'number_same_total']
                ax.plot([r['n_envs'] for r in same], [r[f'err_med_p{p}'] for r in same], '--^', color=BLUE,
                        lw=1.4, markersize=6, markerfacecolor='white', label='median, same total images')
            ax.axhline(limit[p], color=AQUA, ls=':', lw=2, label='infinite data (noise-free limit)')
            ax.axhline(0, color='#999999', lw=0.8)
            ax.axvline(real[knob], color=RED, ls=':', lw=1)
            if knob == 'size':
                ax.set_xscale('log')
            if knob == 'gap':
                ax.invert_xaxis()
            for r, xi in zip(sel, x):
                ax.annotate(f'{100 * r[f"sign_ok_p{p}"]:.0f}%', (xi, r[f'err_q90_p{p}']), textcoords='offset points',
                            xytext=(0, 5), ha='center', fontsize=8, color='#666666')
            style(ax, xlabel if row_i == 1 else None, f'slope error at test p = {p}' if col == 0 else None,
                  title if row_i == 0 else None)
    fig.legend(*axes[0, 2].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, 'figures/tier0_montecarlo.png', 'ColoredMNIST Monte Carlo: estimated − true ACL slope vs the training '
         'envs given to the estimator (red line = the real setup; grey % = draws with the correct sign)')


def main():
    rows, limit = run(collect(Dataset(DATASET)))
    with open('tables/tier0_montecarlo.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()}
                     for r in rows])
    plot(rows, limit)


if __name__ == '__main__':
    main()
