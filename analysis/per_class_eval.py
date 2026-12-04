"""
Per-class breakdown on the test env: ERM accuracy, ATC, agreement among ERM seeds, and cross-agreement
ERM vs another algorithm (same hparam seed). Every comparison is made within a trial, on that trial's
labeled test images, then averaged over trials, so per-trial splits work too.

Run from the repo root:  python analysis/per_class_eval.py [--dataset NAME ...] [--algo_b IRM]
"""
import argparse
from itertools import combinations

import numpy as np

from core.data import DATASETS, Dataset
from core.scores import atc_threshold


def per_class(values, labels, n_classes):
    """values: per-image numbers -> mean per class (nan for absent classes)."""
    return np.array([values[labels == c].mean() if (labels == c).any() else np.nan for c in range(n_classes)])


def evaluate(ds, algo_b):
    erm = [m['seed'] for m in ds.models if m['algo'] == 'ERM']
    other = {m['seed'] for m in ds.models if m['algo'] == algo_b}
    # ATC threshold from ERM's pooled validation predictions (all seeds, trials, training envs)
    val, accs = [], []
    for s in erm:
        for t in ds.trials:
            run = ds.runs('ERM', s, t)
            for e in ds.train_envs:
                if run and (p := ds.probs('ERM', s, t, e)) is not None:
                    val.append(p); accs.append(run[0][f'env{e}_out_acc'])
    threshold = atc_threshold(np.vstack(val), np.mean(accs))

    acc, atc, agr, xagr = [], [], [], []
    for t in ds.trials:
        y = ds.labels(t, ds.test_env)
        probs = {s: p for s in erm if (p := ds.probs('ERM', s, t, ds.test_env)) is not None}
        preds = {s: p.argmax(1) for s, p in probs.items()}
        for s in probs:
            acc.append(per_class(preds[s] == y, y, ds.n_classes))
            atc.append(per_class(probs[s].max(1) > threshold, y, ds.n_classes))
        agr += [per_class(preds[a] == preds[b], y, ds.n_classes) for a, b in combinations(preds, 2)]
        for s in other & set(preds):
            if (q := ds.preds(algo_b, s, t, ds.test_env)) is not None:
                xagr.append(per_class(preds[s] == q, y, ds.n_classes))
    mean = lambda rows: np.nanmean(rows, axis=0) if rows else np.full(ds.n_classes, np.nan)
    return y, mean(acc), mean(atc), mean(agr), mean(xagr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', nargs='+', default=DATASETS, choices=DATASETS)
    parser.add_argument('--algo_b', default='IRM', help='algorithm compared with ERM for cross-agreement')
    args = parser.parse_args()
    for name in args.dataset:
        ds = Dataset(name)
        y, acc, atc, agr, xagr = evaluate(ds, args.algo_b)
        width = max(len(c) for c in ds.class_names) + 1
        print(f'\n{name}   (cross-agreement: ERM vs {args.algo_b})')
        print(f'  {"class":<{width}} | {"N":>6} | {"Acc":>6} | {"ATC":>6} | {"Agr":>6} | {"X-Agr":>6}')
        f = lambda v: f'{100 * v:5.1f}%' if v == v else '    - '
        for c in np.argsort(acc):          # hardest class first
            print(f'  {ds.class_names[c]:<{width}} | {int((y == c).sum()):6d} | {f(acc[c])} | {f(atc[c])} | '
                  f'{f(agr[c])} | {f(xagr[c])}')


if __name__ == '__main__':
    main()
