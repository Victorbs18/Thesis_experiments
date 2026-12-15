"""
Does ACSIncome's test environment (env 9, Michigan) hide subsets with a NEGATIVE ID-OOD correlation, and does
our label-free ERM-referenced estimator detect them?

Subsets are found with OODSelect (Salaudeen et al. 2025, external/OODSelect, used unmodified): its
TestSetFinder / run_optuna (loss_type 'r', Optuna path; Gurobi not used) and prepare_dataset (60/20/20 split
of the predictors, random_state 42).

  Predictors   360 runs = 120 configurations (6 algorithms x 20 hparam seeds) x 3 trials (per-trial splits).
  Examples     all 50,008 MI examples: each run predicted its trial's IN (80%) and OUT (20%) split, and the
               split is split_env's permutation (RandomState(trial)), so every example is mapped back to its
               MI index and every run covers every example.
  X            (360, 50008) correctness flags;  y = ID accuracy = mean OUT accuracy over the 9 training envs
               (the acc_ID of our estimator).
  Estimator    core/acl.py (estimate_acl's steps, per run): c(train env) as in estimate_acl; c(subset) =
               disagreement with the ERM consensus of the same trial, on the subset's examples only, averaged
               over the 120 configurations and the 3 trials (no labels); each run's line in raw accuracy vs c
               through its 9 training envs, read at c(subset). True and estimated probit slopes are fit over
               the held-out test predictors only.

Other datasets (same per-trial split scheme, IN+OUT test predictions saved): --dataset rotatedmnist | coloredmnist.
--direction positive searches for subsets with a POSITIVE correlation instead (for a negative-ACL env such as
ColoredMNIST): OODSelect is given 1 - ID accuracy as target, which flips the probit correlation exactly
(probit(1 - a) = -probit(a)); reported correlations are in the original sign.

Run from the repo root:
  python analysis/oodselect_acsincome.py [--dataset acsincome] [--direction negative]   (selections are cached)
  python analysis/oodselect_acsincome.py --check    (data check only)
Writes results_oodselect/<tag>/ (selections), tables/oodselect_<tag>.csv, figures/oodselect_<tag>.png,
<tag> = acsincome_env9 / rotatedmnist_env5 / coloredmnist_env2 (+ '_positive' for --direction positive)
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')   # CPU: torch.erfinv's CUDA JIT (nvrtc) is broken here; X is small
from core.acl import env_coordinate, erm_consensus, estimate_acl, extrapolate
from core.data import ROOT, Dataset
from core.stats import fit_line

DATASETS = {'acsincome': ('ACSIncome per-trial (env9 MI)', 'acsincome_env9', 'ACSIncome, test env MI'),
            'acsincomeonehot': ('ACSIncome one-hot (env9 MI)', 'acsincomeonehot_env9', 'ACSIncome one-hot, test env MI'),
            'rotatedmnist': ('RotatedMNIST per-trial (env5)', 'rotatedmnist_env5', 'RotatedMNIST, test env 75°'),
            'coloredmnist': ('ColoredMNIST per-trial vast (env2)', 'coloredmnist_env2', 'ColoredMNIST, test env -90%')}
DATASET = DATASETS['acsincome'][0]
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50]
N_RANDOM = 20            # random control subsets per size


def paths(tag):
    return (os.path.join(ROOT, 'results_oodselect', tag), os.path.join(ROOT, 'tables', f'oodselect_{tag}.csv'),
            os.path.join(ROOT, 'figures', f'oodselect_{tag}.png'))
OODSELECT_SRC = os.path.join(ROOT, 'external', 'OODSelect', 'src')


# ---------------------------------------------------------------- 1. data

def split_indices(n, trial, holdout=0.2):
    """src/datasets.py split_env: OUT = perm[:n_val], IN = perm[n_val:], perm = RandomState(trial).permutation(n)."""
    perm = np.random.RandomState(trial).permutation(n)
    n_val = int(n * holdout)
    return perm[:n_val], perm[n_val:]


def build(ds, verbose=True):
    """Correctness matrix over all MI examples, plus everything the estimator needs. Raises if any check fails."""
    env, models = ds.test_env, ds.models
    n_out, n_in = len(ds.labels(0, env)), len(ds.labels(0, env, 'in'))
    n = n_out + n_in
    idx = {t: split_indices(n, t) for t in ds.trials}
    assert all(len(o) == n_out and len(i) == n_in for o, i in idx.values())

    # labels: every trial must give the same label to the same MI index
    y_true = np.full(n, -1)
    for t in ds.trials:
        out_i, in_i = idx[t]
        for pos, lab in ((out_i, ds.labels(t, env)), (in_i, ds.labels(t, env, 'in'))):
            clash = (y_true[pos] >= 0) & (y_true[pos] != lab)
            assert not clash.any(), f'trial {t}: {clash.sum()} labels disagree with another trial'
            y_true[pos] = lab
    assert (y_true >= 0).all()
    raw = _raw_mi_labels() if ds.dtype == 'acsincome' else None
    raw_check = 'raw folktables MI labels not available' if ds.dtype == 'acsincome' else 'no raw-label check'
    if raw is not None:
        assert len(raw) == n and (raw == y_true).all(), 'mapped labels differ from the raw MI labels'
        raw_check = f'mapped labels equal the raw folktables MI labels ({n} examples)'

    rows, preds, missing = [], [], []
    for m in models:
        for t in ds.trials:
            p_out, p_in = ds.preds(m['algo'], m['seed'], t, env), ds.preds(m['algo'], m['seed'], t, env, 'in')
            if p_out is None or p_in is None:
                missing.append((m['algo'], m['seed'], t))
                continue
            p = np.full(n, -1)
            p[idx[t][0]], p[idx[t][1]] = p_out, p_in
            run = ds.runs(m['algo'], m['seed'], t)[0]
            # recorded accuracies must be reproduced by the mapped predictions
            for split, pos in (('out', idx[t][0]), ('in', idx[t][1])):
                acc = float((p[pos] == y_true[pos]).mean())
                assert abs(acc - run[f'env{env}_{split}_acc']) < 1e-6, (m['algo'], m['seed'], t, split, acc)
            train_accs = np.array([run[f'env{e}_out_acc'] for e in ds.train_envs])
            rows.append(dict(algo=m['algo'], seed=m['seed'], trial=t, train_accs=train_accs,
                             id_acc=float(train_accs.mean())))
            preds.append(p)
    preds = np.stack(preds)
    covered = (preds >= 0).all(0)
    X = (preds == y_true).astype(np.float32)[:, covered]
    info = dict(n_predictors=len(rows), n_missing=len(missing), n_examples=n, n_covered=int(covered.sum()),
                n_out=n_out, n_in=n_in, raw_check=raw_check)
    if verbose:
        print(f'{len(rows)} predictors with IN+OUT test predictions ({len(missing)} missing); '
              f'{n} test-env examples ({n_out} OUT + {n_in} IN per trial), {info["n_covered"]} predicted by every '
              f'predictor. Label consistency across trials: ok. {raw_check}. '
              f'Recorded test IN/OUT accuracies reproduced for all {len(rows)} predictors.')
    return dict(X=X, preds=preds[:, covered], y_true=y_true[covered], rows=rows,
                y=np.array([r['id_acc'] for r in rows]), info=info)


def _raw_mi_labels():
    """MI labels straight from the census file, with folktables' ACSIncome filter and target (PINCP > 50000)."""
    try:
        import pandas as pd
        df = pd.read_csv(os.path.join(ROOT, 'data', '2018', '1-Year', 'psam_p26.csv'),
                         usecols=['AGEP', 'PINCP', 'WKHP', 'PWGTP'])
        df = df[(df.AGEP > 16) & (df.PINCP > 100) & (df.WKHP > 0) & (df.PWGTP >= 1)]
        return (df.PINCP > 50000).astype(np.int64).values
    except Exception as e:  # noqa: BLE001 - optional check only
        print(f'  (raw label check skipped: {e})')
        return None


# ---------------------------------------------------------------- 2. estimator on a subset

def estimator_inputs(ds, data):
    """c(train envs) exactly as estimate_acl; per trial, the ERM consensus on every MI example."""
    complete = ds.complete()
    c_train = np.array([env_coordinate(ds, complete, e) for e in ds.train_envs])
    rows, preds = data['rows'], data['preds']
    keys = {(m['algo'], m['seed']) for m in complete}
    per_trial = {}
    for t in ds.trials:
        sel = [i for i, r in enumerate(rows) if r['trial'] == t and (r['algo'], r['seed']) in keys]
        is_erm = np.array([rows[i]['algo'] == 'ERM' for i in sel])
        stack = preds[sel]
        per_trial[t] = (stack != erm_consensus(stack, is_erm, ds.n_classes)).astype(np.float32)  # disagreement
    return c_train, per_trial


def estimate_on(subset, c_train, disagree, rows):
    """Estimated accuracy of every predictor on the subset (unlabeled): c(subset) from the pool's disagreement."""
    c_sub = float(np.mean([d[:, subset].mean() for d in disagree.values()]))
    est, _ = extrapolate(np.stack([r['train_accs'] for r in rows]), c_train, c_sub)
    return est, c_sub


# ---------------------------------------------------------------- 3. OODSelect

def oodselect(X, y, k, epochs, n_trials, workdir, seed=0):
    """OODSelect's own pipeline (scripts/OODSelect.py without wandb): returns the soft selection and the
    hard correlations on the train / val / test predictors."""
    if OODSELECT_SRC not in sys.path:
        sys.path.insert(0, OODSELECT_SRC)
    import torch
    import wandb
    import OODSelect_utils as U
    import pytorch_lightning as pl
    torch.set_num_threads(3)
    wandb.init(mode='disabled')
    pl.seed_everything(seed, workers=True)
    (train_loader, val_loader, _, Xtr, ytr, Xva, yva, Xte, yte) = U.prepare_dataset(X, y)
    study = U.run_optuna(train_loader, val_loader, epochs, Xtr.shape[1], k, 'r', n_trials=n_trials,
                         output_dir=workdir)
    soft = torch.tensor(study.best_trial.user_attrs['soft_selection'])
    corr = {name: U.TestSetFinder.test(Xs, ys, soft, k, 'r')
            for name, Xs, ys in (('train', Xtr, ytr), ('val', Xva, yva), ('test', Xte, yte))}
    wandb.finish()
    return soft.numpy(), corr, study.best_trial.params


def model_split(n):
    """Row indices of prepare_dataset's train / val / test predictors (same calls, same random_state)."""
    from sklearn.model_selection import train_test_split
    rows = np.arange(n)
    temp, test = train_test_split(rows, test_size=0.2, random_state=42)
    train, val = train_test_split(temp, test_size=0.25, random_state=42)
    return train, val, test


def corr_on(X, y, subset):
    """OODSelect's correlation (Pearson R in probit space) of subset accuracy vs ID accuracy."""
    return fit_line(y, X[:, subset].mean(1))['R']


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='data check only')
    parser.add_argument('--fractions', type=float, nargs='+', default=FRACTIONS)
    parser.add_argument('--epochs', type=int, default=3000, help="OODSelect's default")
    parser.add_argument('--optuna_trials', type=int, default=20, help="scripts/OODSelect.py's default")
    parser.add_argument('--redo', action='store_true', help='rerun OODSelect even if a selection is cached')
    parser.add_argument('--dataset', choices=list(DATASETS), default='acsincome')
    parser.add_argument('--direction', choices=['negative', 'positive'], default='negative',
                        help='which correlation the subsets should have')
    args = parser.parse_args()

    name, tag, title = DATASETS[args.dataset]
    sign = 1.0
    if args.direction == 'positive':
        tag, title, sign = tag + '_positive', title + ' (positive subsets)', -1.0
    out_dir, table, figure = paths(tag)

    ds = Dataset(name)
    data = build(ds)
    if args.check:
        return
    X, y, rows = data['X'], data['y'], data['rows']
    target = y if sign > 0 else 1.0 - y        # OODSelect minimises R(subset acc, probit(target))
    n = X.shape[1]
    _, _, test_rows = model_split(len(rows))
    c_train, disagree = estimator_inputs(ds, data)
    os.makedirs(out_dir, exist_ok=True)

    def slopes(subset):
        est, c_sub = estimate_on(subset, c_train, disagree, rows)
        true = fit_line(y[test_rows], X[test_rows][:, subset].mean(1))
        estimated = fit_line(y[test_rows], est[test_rows])
        return true, estimated, c_sub

    out = []
    full = np.arange(n)
    true, estimated, c_sub = slopes(full)
    acl = estimate_acl(ds)
    print(f'\nfull test set: R(held-out) {true["R"]:+.3f}, true slope {true["slope"]:+.3f}, estimated '
          f'{estimated["slope"]:+.3f} (c_train {np.round(c_train, 3)}, c_test {c_sub:.3f}); '
          f'per-configuration estimate_acl on OUT: true {acl["true_slope"]:+.3f}, est {acl["est_slope"]:+.3f}')
    out.append(dict(fraction=1.0, n=n, corr_select=corr_on(X, y, full), corr_val=None,
                    corr_heldout=true['R'], corr_random=true['R'], corr_random_sd=0.0,
                    true_slope=true['slope'], est_slope=estimated['slope'], c_subset=c_sub,
                    sign_match=np.sign(true['slope']) == np.sign(estimated['slope']),
                    random_true_slope=true['slope'], random_est_slope=estimated['slope']))

    rng = np.random.default_rng(0)
    train_rows, val_rows, _ = model_split(len(rows))
    for frac in args.fractions:
        k = int(round(frac * n))
        path = os.path.join(out_dir, f'selection_{k}.npz')
        if os.path.exists(path) and not args.redo:
            saved = np.load(path, allow_pickle=True)
            soft, corr = saved['soft'], json.loads(str(saved['corr']))
        else:
            start = time.time()
            soft, corr, params = oodselect(X, target, k, args.epochs, args.optuna_trials,
                                           os.path.join(out_dir, f'lightning_{k}'))
            np.savez(path, soft=soft, corr=json.dumps(corr), params=json.dumps(params))
            print(f'  OODSelect k={k}: {(time.time() - start) / 60:.1f} min, {corr}')
        corr = {key: sign * v for key, v in corr.items()}   # back to R(subset acc, ID acc)
        subset = np.sort(np.argsort(-soft)[:k])          # = get_binary_selection's top-k
        true, estimated, c_sub = slopes(subset)

        rand = []
        for _ in range(N_RANDOM):
            r = np.sort(rng.choice(n, k, replace=False))
            rt, re_, _ = slopes(r)
            rand.append((rt['R'], rt['slope'], re_['slope']))
        rand = np.array(rand)
        out.append(dict(fraction=frac, n=k, corr_select=corr['train'], corr_val=corr['val'],
                        corr_heldout=corr['test'], corr_random=rand[:, 0].mean(), corr_random_sd=rand[:, 0].std(),
                        true_slope=true['slope'], est_slope=estimated['slope'], c_subset=c_sub,
                        sign_match=bool(np.sign(true['slope']) == np.sign(estimated['slope'])),
                        random_true_slope=rand[:, 1].mean(), random_est_slope=rand[:, 2].mean()))
        o = out[-1]
        print(f'  {frac:5.0%} n={k:6d}  R select {o["corr_select"]:+.3f} / held-out {o["corr_heldout"]:+.3f} / '
              f'random {o["corr_random"]:+.3f}   slope true {o["true_slope"]:+.3f} est {o["est_slope"]:+.3f} '
              f'(c {c_sub:.3f})  {"match" if o["sign_match"] else "MISMATCH"}')

    write(out, data['info'], table)
    plot(out, figure, title)


def write(out, info, table):
    os.makedirs(os.path.dirname(table), exist_ok=True)
    with open(table, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        for o in out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})
    print(f'\nsaved {table}  ({info})')


def plot(out, figure, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [o for o in out if o['fraction'] < 1]
    x = [100 * o['fraction'] for o in rows]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(x, [o['corr_heldout'] for o in rows], 'o-', color='#c0392b', label='OODSelect (held-out predictors)')
    ax.plot(x, [o['corr_select'] for o in rows], 'o--', color='#c0392b', alpha=0.45,
            label='OODSelect (selection predictors)')
    ax.errorbar(x, [o['corr_random'] for o in rows], yerr=[o['corr_random_sd'] for o in rows], fmt='s-',
                color='#34495e', capsize=3, label='Random subset (held-out predictors)')
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xscale('log')
    ax.set_xticks(x, [f'{v:g}%' for v in x])
    ax.set_xlabel('subset size (% of test-env examples)')
    ax.set_ylabel('probit Pearson R (ID vs subset acc.)')
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(figure), exist_ok=True)
    fig.savefig(figure, dpi=200)
    print(f'saved {figure}')


if __name__ == '__main__':
    main()
