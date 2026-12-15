"""
Full comparison, per dataset: true vs estimated ACL, and every selection method of core.scores.METHODS
(CrA with its direction from the sign of the ERM-referenced ACL estimate, CrA-TV, Est, and the
ODP-Bench baselines) against the oracle.

Accuracies follow DomainBed: label-free scores use the test env's 20% OUT split; every method reports the
80% IN accuracy of the configuration it selects; the oracle selects by OUT accuracy. Every ranking uses
the mean over a configuration's trials. Test labels are used only for grading.

Run from the repo root:  python analysis/full_comparison.py [--dataset NAME ...]
Writes tables/full_comparison_{acl,spearman,selection,summary}.csv  (render: analysis/tables_to_html.py)
With --dataset, only those datasets are recomputed; their rows replace the old ones, the rest are kept.
"""
import argparse
import csv
import os

import numpy as np

from core.acl import estimate_acl, regime_of
from core.data import DATASETS, Dataset
from core.scores import METHODS, all_seed_metrics
from core.selection import oracle, rank_correlation, select_by_regime, select_method

SEL_COLS = [m.column for m in METHODS] + ['Oracle']
R_METHODS = [m for m in METHODS if m.rule != 'cra_tv']          # methods that rank by a single score
TRUE_SIGN = ['CrA', 'CrA-TV']                                     # also run with the TRUE sign (column + '*')
POOLED = {  # name: (pool, how)
    'pooled_cra_dg': ('dg', 'CrA'), 'pooled_oracle_dg': ('dg', 'Oracle'), 'pooled_cra_all': ('all', 'CrA'),
    'pooled_cratv_all': ('all', 'CrA-TV'), 'pooled_est_all': ('all', 'Est'), 'pooled_oracle_all': ('all', 'Oracle'),
    'pooled_cra_all_f': ('all', 'CrA-f'), 'pooled_cratv_all_f': ('all', 'CrA-TV-f'), 'pooled_est_all_f': ('all', 'Est-f'),
}
METHOD = {m.column: m for m in METHODS}


def select_all(pool, regime, report='test_in'):
    """{column: (accuracy, std, selected key)} for every method, plus the oracle."""
    sel = {m.column: select_method(pool, m, regime, report) for m in METHODS}
    sel['Oracle'] = oracle(pool, report)
    return sel


def check_labels(ds):
    """Every run must reproduce its RECORDED test accuracy from its saved predictions and the test labels:
    then all algorithms were scored on the same labeled images."""
    try:
        labels = {t: ds.labels(t, ds.test_env) for t in ds.trials}
    except Exception as e:
        return False, f'labels unavailable ({type(e).__name__}: {e})'
    bad, missing = {}, 0
    for r in ds.records:
        t = r['args']['trial_seed']
        pred = ds.preds(r['algorithm'], r['args']['hparams_seed'], t, ds.test_env)
        if pred is None:
            missing += 1
        elif not (len(pred) == len(labels[t])
                  and abs((pred == labels[t]).mean() - r[f'env{ds.test_env}_out_acc']) < 1e-6):
            bad[r['algorithm']] = bad.get(r['algorithm'], 0) + 1
    n = len(ds.records) - missing
    note = f'{n}/{n} runs with saved predictions' + (f', {missing} runs without' if missing else '')
    source = ds.labels_source(ds.trials[0])
    if not bad:
        return True, f'{note} reproduce their recorded test accuracy ({source})'
    detail = ', '.join(f'{a}: {k} runs' for a, k in bad.items())
    return False, f'{note}; recorded accuracy NOT reproduced for {detail} ({source})'


def pct(v):
    return round(100 * v, 2) if v is not None else None


def fmt(v, sd=None):
    return '-' if v is None else f'{100 * v:.1f}' + (f'±{100 * sd:.1f}' if sd is not None else '')


def write_csv(path, rows, keep_others=False):
    """Write rows; with keep_others, first keep the existing rows of the datasets not recomputed now.
    Rows are ordered as in core.data.DATASETS."""
    if keep_others and os.path.exists(path):
        done = {r['dataset'] for r in rows}
        with open(path, newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r['dataset'] not in done] + rows
        order = {name: i for i, name in enumerate(DATASETS)}
        rows.sort(key=lambda r: order.get(r['dataset'], len(order)))     # stable: keeps algorithm order
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'saved {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', nargs='+', default=DATASETS, choices=DATASETS)
    args = parser.parse_args()
    tables = {'acl': [], 'spearman': [], 'selection': [], 'summary': []}
    for name in args.dataset:
        ds = Dataset(name)
        acl = estimate_acl(ds)
        regime, true_regime = regime_of(acl['est_slope']), regime_of(acl['true_slope'])
        metrics = all_seed_metrics(ds, acl['est_acc'])
        dg = [a for a in metrics if a != 'ERM']
        sel = {}
        for algo, pool in metrics.items():
            sel[algo] = select_all(pool, regime)
            sel[algo].update({c + '*': select_method(pool, METHOD[c], true_regime) for c in TRUE_SIGN})
        ok, msg = check_labels(ds)

        print(f'\n{"=" * 110}\n{name}  ({len(ds.models)} models: {", ".join(ds.algos)})')
        print(f'  test labels identical across algorithms: {"yes" if ok else "NO"} - {msg}')
        print(f'  ACL true      : slope {acl["true_slope"]:+.2f}  R {acl["true_R"]:+.2f} -> {true_regime}'
              f'  (OUT split: slope {acl["true_slope_out"]:+.2f})')
        print(f'  ACL estimated : slope {acl["est_slope"]:+.2f}  R {acl["est_R"]:+.2f} -> {regime}'
              f'  (c train {acl["c_train"].round(3)}, test {acl["c_test"]:.3f}; '
              f'per-model error {100 * acl["mae"]:.1f} pts)')

        print('\n  Spearman r with true test accuracy, over hparam seeds')
        print('  ' + f'{"algo":9s}{"N":>3s} |' + ''.join(f'{m.column:>7s}' for m in R_METHODS))
        for algo, pool in metrics.items():
            r = {m.column: rank_correlation(pool, m.key) for m in R_METHODS}
            print('  ' + f'{algo:9s}{len(pool):3d} |'
                  + ''.join(f'{v:+7.2f}' if v is not None else f'{"-":>7s}' for v in r.values()))
            tables['spearman'].append({'dataset': name, 'algorithm': algo, 'n_seeds': len(pool),
                                       **{c: (round(v, 3) if v is not None and v == v else None)
                                          for c, v in r.items()}})

        print(f'\n  True test accuracy (%) of the selected seed   [direction: {regime}]')
        print('  ' + f'{"algo":9s} |' + ''.join(f'{c:>11s}' for c in SEL_COLS))
        for algo, s in sel.items():
            print('  ' + f'{algo:9s} |' + ''.join(f'{fmt(*s[c][:2]):>11s}' for c in SEL_COLS))
            cols = SEL_COLS + [c + '*' for c in TRUE_SIGN]
            tables['selection'].append({'dataset': name, 'algorithm': algo, 'direction': regime,
                                        **{c: pct(s[c][0]) for c in cols}, **{c + '_std': pct(s[c][1]) for c in cols}})

        def mean_over_dg(c):
            vals = [sel[a][c][0] for a in dg if sel[a][c][0] is not None]
            return float(np.mean(vals)) if vals else None
        tables['summary'].append({'dataset': name, 'n_dg_algorithms': len(dg), 'direction': regime,
                                  **{c: pct(mean_over_dg(c)) for c in SEL_COLS + [c + '*' for c in TRUE_SIGN]}})

        pools = {'dg': {f'{a} s{s}': d for a in dg for s, d in metrics[a].items()},
                 'all': {f'{a} s{s}': d for a in metrics for s, d in metrics[a].items()}}
        pooled = {k: (oracle(pools[p]) if how == 'Oracle' else select_method(pools[p], METHOD[how], regime))
                  for k, (p, how) in POOLED.items()}
        print()
        for k, (acc, sd, key) in pooled.items():
            print(f'  {k:18s}: {key} -> {fmt(acc, sd)}%')

        tables['acl'].append({
            'dataset': name, 'n_models': len(ds.models), 'algorithms': ' '.join(ds.algos),
            'true_slope': round(acl['true_slope'], 3), 'true_R': round(acl['true_R'], 3),
            'est_slope': round(acl['est_slope'], 3), 'est_R': round(acl['est_R'], 3),
            'true_regime': true_regime, 'est_regime': regime, 'sign_match': regime == true_regime,
            'ood_estimate_mae_pts': pct(acl['mae']),
            'c_train': ' '.join(f'{c:.3f}' for c in acl['c_train']), 'c_test': round(acl['c_test'], 3),
            **{f'{k}_pick': v[2] for k, v in pooled.items()}, **{f'{k}_acc': pct(v[0]) for k, v in pooled.items()},
            'labels_check': ('ok: ' if ok else 'FAILED: ') + msg,
        })

    for key, rows in tables.items():
        write_csv(f'tables/full_comparison_{key}.csv', rows, keep_others=args.dataset != DATASETS)


if __name__ == '__main__':
    main()
