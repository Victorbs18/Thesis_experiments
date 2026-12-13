"""
Sign-guided test-time adaptation (pilot): how much can the label-free ACL estimate give beyond SELECTING
one configuration, when we may also use the unlabeled test inputs?

Transductive, on the test env's 20% OUT split (the only split whose features were saved); test labels are
used only for grading. All picks are made once on trial-averaged label-free scores, pooled over all
configurations of all algorithms; every row is then evaluated per trial and averaged.

  Selection (no adaptation)  Est pick, CrA-TV pick, Oracle (best OUT accuracy: the ceiling of selection)
  Vote                       majority of the pool's predictions: all models / top-k by Est (ERM kept) /
                             top-k by Est without ERM when the estimated ACL is negative (sign-guided)
  Self-training              logistic regression on the frozen features of the CrA-TV pick, trained on
                             confident pseudo-labels of the test inputs, predicting every test input:
                             labels from the ERM consensus (naive) / from the sign-guided vote / the same
                             plus a penalty on agreeing with the ERM consensus (negative ACL only)

Run from the repo root:  python analysis/tta_coloredmnist.py [--dataset NAME] [--k 10]
Writes tables/tta_<dataset>.csv
"""
import argparse
import csv
import os
import re

import numpy as np
import torch

from core.acl import erm_consensus, estimate_acl, regime_of
from core.data import Dataset

CONFIDENT = 0.8      # keep a pseudo-label when at least this fraction of the voters agree
LAMBDA = 1.0         # weight of the anti-ERM penalty
L2 = 1e-3


def features(ds, m, t):
    path = os.path.join(ds.preds_dir, f'{m["algo"]}_hpseed{m["seed"]}_trial{t}_testenv{ds.test_env}_features.npy')
    return np.load(path) if os.path.exists(path) else None


def vote(stack, n_classes):
    """Majority class per image and the fraction of voters that chose it."""
    counts = np.stack([(stack == k).sum(0) for k in range(n_classes)])
    return counts.argmax(0), counts.max(0) / len(stack)


def self_train(X, pseudo, keep, n_classes, anti=None, lam=LAMBDA, epochs=300, seed=0):
    """Linear softmax head on frozen features X: CE on the kept pseudo-labels (+ lam * mean
    -log(1 - p(anti)) over all inputs, i.e. a push away from the ERM consensus). Returns predictions."""
    torch.manual_seed(seed)
    X = torch.tensor((X - X.mean(0)) / (X.std(0) + 1e-6), dtype=torch.float32)
    head = torch.nn.Linear(X.shape[1], n_classes)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=L2)
    y, keep = torch.tensor(pseudo), torch.tensor(keep)
    for _ in range(epochs):
        opt.zero_grad()
        logits = head(X)
        loss = torch.nn.functional.cross_entropy(logits[keep], y[keep])
        if anti is not None:
            p_anti = logits.softmax(1).gather(1, torch.tensor(anti)[:, None]).squeeze(1)
            loss = loss - lam * torch.log1p(-p_anti.clamp(max=1 - 1e-6)).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return head(X).argmax(1).numpy()


def crossagr(ds, models):
    """Mean agreement of each model with the ERM seeds on the test OUT split (ERM: the other ERM seeds)."""
    erm = [j for j, m in enumerate(models) if m['algo'] == 'ERM']
    per_trial = []
    for t in ds.trials:
        stack = ds.stack(models, t, ds.test_env)
        per_trial.append([(stack[[j for j in erm if j != i]] == stack[i]).mean() for i in range(len(models))])
    return np.mean(per_trial, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='ColoredMNIST per-trial vast (env2)')
    parser.add_argument('--k', type=int, default=10, help='voters kept by estimated accuracy')
    args = parser.parse_args()

    ds = Dataset(args.dataset)
    acl = estimate_acl(ds)
    models = ds.complete()
    regime = regime_of(acl['est_slope'])
    negative = regime == 'well-specified'
    est = np.array([acl['est_acc'][(m['algo'], m['seed'])] for m in models])
    is_erm = np.array([m['algo'] == 'ERM' for m in models])
    cra = crossagr(ds, models)
    tv = np.array([m['id_acc'] for m in models])
    ood = np.array([m['ood_acc'] for m in models])

    name = lambda i: f'{models[i]["algo"]} s{models[i]["seed"]}'
    pick = {'Est': int(np.argmax(est)),
            'CrA-TV': int(np.argmin(cra) if negative else np.argmax(tv)),
            'Oracle': int(np.argmax(ood))}
    top_all = np.argsort(-est)[:args.k]
    top_sign = np.argsort(-np.where(is_erm & negative, -np.inf, est))[:args.k]
    host = pick['CrA-TV']

    print(f'{ds.name}: {len(models)} models, estimated ACL slope {acl["est_slope"]:+.2f} -> {regime}'
          f' (true {acl["true_slope"]:+.2f})')
    print('  picks: ' + ', '.join(f'{k} = {name(i)}' for k, i in pick.items())
          + f'; self-training host = {name(host)}')
    print(f'  top-{args.k} sign-guided voters: ' + ', '.join(name(i) for i in top_sign))

    rows = {}
    def add(label, t, acc, extra=None):
        rows.setdefault(label, {'acc': [], 'pl_acc': [], 'coverage': []})
        rows[label]['acc'].append(acc)
        if extra:
            rows[label]['pl_acc'].append(extra[0])
            rows[label]['coverage'].append(extra[1])

    for t in ds.trials:
        y = ds.labels(t, ds.test_env)
        stack = ds.stack(models, t, ds.test_env)
        acc = lambda p: float((p == y).mean())
        for k, i in pick.items():
            add(f'select: {k}', t, acc(stack[i]))

        erm_lab = erm_consensus(stack, is_erm, ds.n_classes)
        add('vote: ERM consensus', t, acc(erm_lab))
        add('vote: all models (no sign)', t, acc(vote(stack, ds.n_classes)[0]))
        add(f'vote: top-{args.k} by Est (no sign)', t, acc(vote(stack[top_all], ds.n_classes)[0]))
        lab, conf = vote(stack[top_sign], ds.n_classes)
        add(f'vote: top-{args.k} by Est, sign-guided', t, acc(lab))

        X = features(ds, models[host], t)
        if X is None:
            continue
        everything = np.ones(len(y), bool)
        p = self_train(X, erm_lab, everything, ds.n_classes)
        add('self-train: ERM-consensus labels (naive)', t, acc(p), (acc(erm_lab), 1.0))
        keep = conf >= CONFIDENT
        pl = (float((lab[keep] == y[keep]).mean()), float(keep.mean()))
        p = self_train(X, lab, keep, ds.n_classes)
        add('self-train: sign-guided vote labels', t, acc(p), pl)
        if negative:
            p = self_train(X, lab, keep, ds.n_classes, anti=erm_lab)
            add('self-train: sign-guided + anti-ERM penalty', t, acc(p), pl)

    print(f'\n  test OUT accuracy (%), mean ± std over {len(ds.trials)} trials'
          f'      [pseudo-labels: accuracy on the kept inputs, fraction kept]')
    out = []
    for label, r in rows.items():
        a = 100 * np.array(r['acc'])
        line = f'  {label:45s} {a.mean():5.1f} ± {a.std():4.1f}'
        if r['pl_acc']:
            line += f'      [{100 * np.mean(r["pl_acc"]):5.1f}%, {100 * np.mean(r["coverage"]):5.1f}% kept]'
        print(line)
        out.append({'dataset': ds.name, 'method': label, 'acc': round(a.mean(), 2), 'std': round(a.std(), 2),
                    'pseudo_label_acc': round(100 * np.mean(r['pl_acc']), 2) if r['pl_acc'] else None,
                    'kept': round(100 * np.mean(r['coverage']), 2) if r['coverage'] else None})

    path = f'tables/tta_{re.sub(r"[^a-z0-9]+", "_", ds.name.lower()).strip("_")}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f'\nsaved {path}')


if __name__ == '__main__':
    main()
