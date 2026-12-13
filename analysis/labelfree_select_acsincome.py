"""
Label-free OODSelect: can we find WELL-SPECIFIED subsets (negative ID-OOD slope) of ACSIncome's MI test env,
which is misspecified as a whole (slope ~ +1.1), WITHOUT test labels?

Same data and predictor split as oodselect_acsincome.py (360 runs x 50,008 MI examples; OODSelect's
60/20/20 split of the predictors). Every selection rule below uses only test PREDICTIONS of the selection
predictors (60% + 20%) and their ID accuracy (training-env validation labels); test labels are used only to
grade the subset, on the held-out 20% of predictors.

  dis-high / dis-low   rank examples by d_i = fraction of the pool disagreeing with the ERM consensus (the
                       per-example version of our estimator's c); take the top / bottom k. Our estimator
                       reads a subset only through c(S) = mean d_i, so one of the two ends is, by construction,
                       the subset whose ESTIMATED slope is most negative ('est-guided' = that end).
  pseudo-pool          OODSelect's per-example objective with pseudo-labels: pseudo-correct = agrees with the
                       majority vote of the whole pool; pick the k examples whose pseudo-correctness is most
                       negatively correlated with ID accuracy across predictors.
  pseudo-erm           the same with the ERM consensus as pseudo-label.
  random               control (mean over 20 draws).

Run from the repo root:  python analysis/labelfree_select_acsincome.py
Writes tables/labelfree_select_acsincome_env9.csv and figures/labelfree_select_acsincome_env9.png
"""
import csv
import os

import numpy as np

from core.acl import erm_consensus
from core.data import ROOT, Dataset
from core.stats import fit_line
from oodselect_acsincome import DATASET, FRACTIONS, build, estimate_on, estimator_inputs, model_split

TABLE = os.path.join(ROOT, 'tables', 'labelfree_select_acsincome_env9.csv')
FIGURE = os.path.join(ROOT, 'figures', 'labelfree_select_acsincome_env9.png')
N_RANDOM = 20


def column_corr(A, y):
    """Pearson correlation of every column of A (rows = predictors) with y; constant columns -> 0."""
    Ac, yc = A - A.mean(0), y - y.mean()
    den = np.sqrt((Ac ** 2).sum(0) * (yc ** 2).sum())
    return np.divide(Ac.T @ yc, den, out=np.zeros(A.shape[1]), where=den > 0)


def main():
    ds = Dataset(DATASET)
    data = build(ds)
    X, y, rows, preds = data['X'], data['y'], data['rows'], data['preds']
    n = X.shape[1]
    train, val, test = model_split(len(rows))
    sel = np.sort(np.r_[train, val])
    c_train, disagree = estimator_inputs(ds, data)

    # ---- label-free per-example scores, from the selection predictors only
    trial = np.array([r['trial'] for r in rows])
    is_erm = np.array([r['algo'] == 'ERM' for r in rows])
    d = np.zeros(n)
    erm_lab = {}
    for t in ds.trials:
        rt = sel[trial[sel] == t]
        erm_lab[t] = erm_consensus(preds[rt], is_erm[rt], ds.n_classes)
        d += (preds[rt] != erm_lab[t]).mean(0) / len(ds.trials)
    pool_lab = np.stack([(preds[sel] == k).sum(0) for k in range(ds.n_classes)]).argmax(0)
    pseudo_pool = column_corr((preds[sel] == pool_lab).astype(np.float32), y[sel])
    pseudo_erm = column_corr(np.stack([(preds[i] == erm_lab[trial[i]]) for i in sel]).astype(np.float32), y[sel])

    # which end of d makes OUR estimated slope more negative?
    def est_slope(subset):
        est, c = estimate_on(subset, c_train, disagree, rows)
        return fit_line(y[test], est[test])['slope'], c
    order = np.argsort(d)
    probe = int(0.05 * n)
    s_high, s_low = est_slope(order[-probe:])[0], est_slope(order[:probe])[0]
    guided = 'dis-high' if s_high < s_low else 'dis-low'
    print(f'estimated slope on the 5% most / least disagreeing examples: {s_high:+.2f} / {s_low:+.2f} '
          f'-> est-guided end = {guided}')

    rules = {'dis-high': -d, 'dis-low': d, 'pseudo-pool': pseudo_pool, 'pseudo-erm': pseudo_erm}
    rng = np.random.default_rng(0)
    y_true = data['y_true']
    out = []
    for frac in FRACTIONS:
        k = int(round(frac * n))
        picks = {name: np.sort(np.argsort(score, kind='stable')[:k]) for name, score in rules.items()}
        picks.update({f'random#{i}': np.sort(rng.choice(n, k, replace=False)) for i in range(N_RANDOM)})
        res = {}
        for name, S in picks.items():
            true = fit_line(y[test], X[test][:, S].mean(1))
            es, c = est_slope(S)
            erm_wrong = float(np.mean([(erm_lab[t][S] != y_true[S]).mean() for t in ds.trials]))
            res[name] = dict(R=true['R'], true_slope=true['slope'], est_slope=es, c=c, erm_wrong=erm_wrong,
                             acc=float(X[test][:, S].mean()))
        rand = {key: np.mean([res[f'random#{i}'][key] for i in range(N_RANDOM)]) for key in res['dis-high']}
        for name in list(rules) + ['random']:
            r = rand if name == 'random' else res[name]
            out.append(dict(fraction=frac, n=k, rule=name + (' (est-guided)' if name == guided else ''),
                            R_heldout=r['R'], true_slope=r['true_slope'], est_slope=r['est_slope'],
                            sign_match=bool(np.sign(r['true_slope']) == np.sign(r['est_slope'])),
                            c_subset=r['c'], erm_consensus_wrong=r['erm_wrong'], mean_acc=r['acc']))
        print(f'\n{frac:.0%} (n={k})')
        for o in out[-len(rules) - 1:]:
            print(f'  {o["rule"]:24s} R {o["R_heldout"]:+.3f}  slope true {o["true_slope"]:+.2f} '
                  f'est {o["est_slope"]:+.2f}  c {o["c_subset"]:.3f}  ERM wrong {o["erm_consensus_wrong"]:.0%}  '
                  f'acc {o["mean_acc"]:.0%}')

    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    with open(TABLE, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()} for o in out)
    print(f'\nsaved {TABLE}')
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    styles = {'dis-high': ('#c0392b', 'o-'), 'dis-low': ('#e67e22', 'o-'), 'pseudo-pool': ('#2980b9', '^-'),
              'pseudo-erm': ('#8e44ad', 'v-'), 'random': ('#34495e', 's--')}
    for rule, (color, fmt) in styles.items():
        pts = [o for o in out if o['rule'].split(' ')[0] == rule]
        label = pts[0]['rule']
        ax.plot([100 * o['fraction'] for o in pts], [o['R_heldout'] for o in pts], fmt, color=color, label=label)
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xscale('log')
    xs = [100 * f for f in FRACTIONS]
    ax.set_xticks(xs, [f'{v:g}%' for v in xs])
    ax.set_xlabel('subset size (% of MI test examples)')
    ax.set_ylabel('true probit R, held-out predictors')
    ax.set_title('ACSIncome MI: label-free subset selection')
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIGURE), exist_ok=True)
    fig.savefig(FIGURE, dpi=200)
    print(f'saved {FIGURE}')


if __name__ == '__main__':
    main()
