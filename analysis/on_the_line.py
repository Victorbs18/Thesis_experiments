"""
Accuracy-on-the-line and agreement-on-the-line per algorithm (Miller et al. 2021; Baek et al. 2022;
the R table of Salaudeen et al. 2025).

  ACL: probit line of test accuracy (OUT split) vs ID accuracy over an algorithm's hparam seeds
  AGL: probit line of test agreement vs ID agreement over pairs of its seeds, compared within a trial
       (same images) and averaged over trials

Run from the repo root:  python analysis/on_the_line.py [--dataset NAME ...] [--plot]
--plot writes figures/on_the_line_<dataset>.png (ACL scatter, probit axes, one line per algorithm).
"""
import argparse

import numpy as np

from core.data import DATASETS, Dataset
from core.plotting import plt, save, style
from core.stats import agreement_matrix, fit_line, probit


def per_algorithm(ds):
    rows = {}
    for algo in ds.algos:
        models = [m for m in ds.models if m['algo'] == algo]
        acl = fit_line([m['id_acc'] for m in models], [m['ood_acc'] for m in models])
        complete = ds.complete(models)
        agl = None
        if len(complete) >= 3:
            agree = lambda env, t: agreement_matrix(ds.stack(complete, t, env), ds.n_classes)
            agr_id = np.mean([np.mean([agree(e, t) for e in ds.train_envs], axis=0) for t in ds.trials], axis=0)
            agr_test = np.mean([agree(ds.test_env, t) for t in ds.trials], axis=0)
            pairs = np.triu_indices(len(complete), k=1)
            agl = fit_line(agr_id[pairs], agr_test[pairs])
        rows[algo] = dict(models=models, acl=acl, agl=agl)
    return rows


def plot(ds, rows):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.tab10(np.arange(len(rows)))
    for (algo, r), color in zip(rows.items(), colors):
        x = probit([m['id_acc'] for m in r['models']])
        ax.scatter(x, probit([m['ood_acc'] for m in r['models']]), color=color, s=40, edgecolors='white',
                   label=f'{algo} (R = {r["acl"]["R"]:+.2f})')
        grid = np.linspace(x.min(), x.max(), 50)
        ax.plot(grid, r['acl']['intercept'] + r['acl']['slope'] * grid, '--', color=color, lw=2)
    ax.legend(fontsize=9, frameon=False)
    style(ax, 'probit(ID accuracy)', 'probit(test accuracy)')
    save(fig, f'figures/on_the_line_{ds.name.split(" (")[0].replace(" ", "_")}_env{ds.test_env}.png',
         f'Accuracy on the line per algorithm: {ds.name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', nargs='+', default=DATASETS, choices=DATASETS)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    for name in args.dataset:
        ds = Dataset(name)
        rows = per_algorithm(ds)
        print(f'\n{name}\n  {"algorithm":10s} {"ACL R":>7s} {"slope":>7s} {"p":>9s} | {"AGL R":>7s} {"slope":>7s} {"pairs":>6s}')
        for algo, r in rows.items():
            a, g = r['acl'], r['agl']
            agl = f'{g["R"]:+7.2f} {g["slope"]:+7.2f} {g["n"]:6d}' if g else f'{"-":>7s} {"-":>7s} {"-":>6s}'
            print(f'  {algo:10s} {a["R"]:+7.2f} {a["slope"]:+7.2f} {a["p_value"]:9.1e} | {agl}')
        if args.plot:
            plot(ds, rows)


if __name__ == '__main__':
    main()
