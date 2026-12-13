"""
Sign-guided last-layer adaptation. If the estimated ACL is negative ('well-specified': ERM is misled on
the test env), take the selected configuration, freeze its featurizer and fine-tune ONLY its classifier
(starting from its trained weights) on

    original loss  CE on the labeled training envs (80% IN splits)
  + lam * mean over the UNLABELED test inputs of  -log(1 - p(ERM-consensus class))

i.e. keep fitting the training data while disagreeing with the ERM pool on the test env. Test labels are
used only for grading (test IN = DomainBed's reported split, test OUT also shown). lam = 0 is the control:
the same fine-tuning without the penalty.

The sweeps' weights were not downloaded, so each selected configuration is retrained first (same hparams
from records.json, same per-trial data split, same seeds; one child process per run) and checked against
its recorded accuracy. Weights are cached in results_tta/.

Run from the repo root:  python analysis/tta_head.py [--dataset NAME] [--lams 0 0.1 0.3 1 3] [--trials 0]
Writes tables/tta_head_<dataset>.csv
"""
import argparse
import copy
import csv
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # deterministic cuBLAS
import torch  # noqa: E402

from core.acl import erm_consensus, estimate_acl, regime_of
from core.data import ROOT, Dataset, add_repo_to_path

add_repo_to_path()
from domainbed import algorithms as db_algorithms        # noqa: E402
from src.datasets import DATASET_CONFIGS, get_dataset    # noqa: E402
from src.train import evaluate, load_model, make_infinite_loader, save_model_weights  # noqa: E402

DATASET_ARGS = {   # Dataset name -> (main.py dataset, backbone)
    'ColoredMNIST per-trial vast (env2)': ('ColoredMNIST', 'cnn'),
    'RotatedMNIST per-trial (env5)': ('RotatedMNIST', 'cnn'),
}
WEIGHTS_DIR = os.path.join(ROOT, 'results_tta', '{}', 'models')
STEPS, LR = 500, 1e-3
DUAL_LR = 10.0       # step of the Lagrange multiplier in the constrained variant
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def weights_path(ds, m, t):
    return os.path.join(WEIGHTS_DIR.format(DATASET_ARGS[ds.name][0].lower()),
                        f'{m["algo"]}_hpseed{m["seed"]}_trial{t}_weights.pt')


def retrain(ds, m, t):
    """Weights of configuration m, trial t: retrained once (in a fresh child process, so the analysis kept
    in memory here does not compete with training for RAM), then cached."""
    path = weights_path(ds, m, t)
    if not os.path.exists(path):
        subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--dataset', ds.name,
                        '--retrain', m['algo'], str(m['seed']), str(t)], check=True)
    return path


def retrain_child(name, algo, seed, t):
    """Child process: load one trial's data, retrain one configuration with its recorded hparams, save it."""
    ds = Dataset(name)
    run = ds.runs(algo, seed, t)[0]
    data, backbone = DATASET_ARGS[name]
    splits = get_dataset(data, data_dir=os.path.join(ROOT, 'data'), test_env_idx=ds.test_env, backbone=backbone,
                         split_mode='per_trial', n_trials=t + 1)[t]
    out_dir = os.path.dirname(weights_path(ds, {'algo': algo, 'seed': seed}, t))
    hp, train_envs = run['hparams'], [splits[e][0] for e in ds.train_envs]
    # the training loop of src.train.run_single (same seeds, algorithm, loaders, steps); its evaluation is
    # replaced by one on the CPU below, because the shared 4 GB laptop GPU ran out of memory there
    torch.manual_seed(t)
    np.random.seed(t)
    random.seed(t)
    input_shape = tuple(train_envs[0]['images'].shape[1:])
    algorithm = getattr(db_algorithms, algo)(input_shape, ds.n_classes, len(train_envs), hp).to(DEVICE)
    loaders = [make_infinite_loader(env, hp['batch_size'], DEVICE) for env in train_envs]
    t0 = time.time()
    for _ in range(DATASET_CONFIGS[data]['n_steps']):
        algorithm.train()
        algorithm.update([next(loader) for loader in loaders])
    minutes = (time.time() - t0) / 60
    del loaders
    os.makedirs(out_dir, exist_ok=True)
    save_model_weights(algorithm, algo, seed, t, input_shape, ds.n_classes, hp, out_dir, {})
    algorithm = algorithm.cpu()
    torch.cuda.empty_cache()
    acc = evaluate(algorithm, splits[ds.test_env][1], 'cpu')
    key = f'env{ds.test_env}_out_acc'
    print(f'    retrained {algo} s{seed} trial {t}: test OUT {acc:.3f} (recorded {run[key]:.3f}), '
          f'{minutes:.1f} min', flush=True)


def env_tensors(env):
    return env['images'], env['labels']


@torch.no_grad()
def embed(featurizer, x, bs=1024):
    return torch.cat([featurizer(x[i:i + bs]) for i in range(0, len(x), bs)])   # CPU: the GPU is the trainer's


def train_ce(head, train):
    return torch.stack([torch.nn.functional.cross_entropy(head(f), y) for f, y in train]).mean()


def anti_erm(head, test_x, anti):
    """Mean over the test inputs of -log(1 - p(ERM-consensus class)): small when the head disagrees with ERM."""
    p = head(test_x).softmax(1).gather(1, anti[:, None]).squeeze(1)
    return -torch.log1p(-p.clamp(max=1 - 1e-6)).mean()


def adapt(model, train, test_x, anti, lam):
    """Copy of the classifier, fine-tuned on test inputs + training data. Returns it.
    lam (number): CE(train) + lam * anti-ERM penalty(test).
    lam = 'constrained': minimise the anti-ERM penalty subject to CE(train) <= CE(train) of the original head,
    by dual ascent on a Lagrange multiplier mu (it grows while the training loss is above that level)."""
    head = _clone(model[1])
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    if lam == 'constrained':
        with torch.no_grad():
            limit = float(train_ce(model[1].cpu(), train))
        mu = 0.0
    for _ in range(STEPS):
        opt.zero_grad()
        ce = train_ce(head, train)
        if lam == 'constrained':
            loss = anti_erm(head, test_x, anti) + mu * ce
        else:
            loss = ce + (lam * anti_erm(head, test_x, anti) if lam > 0 else 0)
        loss.backward()
        opt.step()
        if lam == 'constrained':
            mu = max(0.0, mu + DUAL_LR * (float(ce) - limit))
    return head


def _clone(module):
    head = copy.deepcopy(module).cpu()
    for p in head.parameters():
        p.requires_grad_(True)
    return head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='ColoredMNIST per-trial vast (env2)', choices=list(DATASET_ARGS))
    parser.add_argument('--lams', nargs='+', type=float, default=[0, 0.1, 0.3, 1, 3])
    parser.add_argument('--no-constrained', action='store_true', help='skip the constrained variant')
    parser.add_argument('--trials', nargs='+', type=int, help='only these trials (default: all)')
    parser.add_argument('--retrain', nargs=3, metavar=('ALGO', 'SEED', 'TRIAL'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True   # as main.py
    torch.use_deterministic_algorithms(True)
    if args.retrain:
        algo, seed, t = args.retrain
        return retrain_child(args.dataset, algo, int(seed), int(t))

    ds = Dataset(args.dataset)
    acl = estimate_acl(ds)
    regime = regime_of(acl['est_slope'])
    print(f'{ds.name}: estimated ACL slope {acl["est_slope"]:+.2f} -> {regime} (true {acl["true_slope"]:+.2f})')
    if regime != 'well-specified':
        print('  positive ACL: ERM is the right guide, no anti-ERM adaptation is done.')
        return

    # the selected configurations, pooled over all algorithms (trial-averaged, label-free scores)
    models = ds.complete()
    is_erm = np.array([m['algo'] == 'ERM' for m in models])
    est = np.array([acl['est_acc'][(m['algo'], m['seed'])] for m in models])
    erm_idx = np.flatnonzero(is_erm)
    cra = np.mean([[(s[[j for j in erm_idx if j != i]] == s[i]).mean() for i in range(len(models))]
                   for s in (ds.stack(models, t, ds.test_env) for t in ds.trials)], axis=0)
    picks = {'Est': models[int(np.argmax(est))], 'CrA-TV': models[int(np.argmin(cra))]}
    print('  selected: ' + ', '.join(f'{k} = {m["algo"]} s{m["seed"]}' for k, m in picks.items()))

    trials = args.trials or ds.trials
    for t in trials:                      # retrain first, one child process per run
        for m in picks.values():
            retrain(ds, m, t)

    name, backbone = DATASET_ARGS[ds.name]
    data = get_dataset(name, data_dir=os.path.join(ROOT, 'data'), test_env_idx=ds.test_env, backbone=backbone,
                       split_mode='per_trial', n_trials=max(trials) + 1)
    erm_models = [m for m in models if m['algo'] == 'ERM']

    results = {}   # (pick, lam) -> per-trial dicts
    for t in trials:
        splits = data[t]
        test_in, test_out = env_tensors(splits[ds.test_env][0]), env_tensors(splits[ds.test_env][1])
        assert np.array_equal(test_out[1].numpy(), ds.labels(t, ds.test_env)), 'data split differs from the sweep'
        # ERM consensus on the test inputs (from the saved ERM predictions: no retraining of ERM needed)
        anti = torch.tensor(np.concatenate([erm_consensus(ds.stack(erm_models, t, ds.test_env, split), np.ones(
            len(erm_models), bool), ds.n_classes) for split in ('in', 'out')]))
        if ds.n_classes == 2:   # no model at all: answer the opposite of the ERM consensus
            flip = 1 - anti
            results.setdefault(('baseline', 'flip'), []).append(dict(
                test_in=float((flip[:len(test_in[1])] == test_in[1]).float().mean()),
                test_out=float((flip[len(test_in[1]):] == test_out[1]).float().mean()),
                train_val=float('nan'), agree_erm=0.0, d_train_loss=float('nan'), erm_in=0.0))
        for pick, m in picks.items():
            model = load_model(weights_path(ds, m, t), 'cpu')
            f = lambda x: embed(model[0], x)
            train = [(f(x), y) for x, y in (env_tensors(splits[e][0]) for e in ds.train_envs)]
            val = [(f(x), y) for x, y in (env_tensors(splits[e][1]) for e in ds.train_envs)]
            fin, fout = f(test_in[0]), f(test_out[0])
            test_x = torch.cat([fin, fout])
            n_in = len(fin)
            erm_in = float((anti[:n_in] == test_in[1]).float().mean())
            with torch.no_grad():
                ce0 = float(train_ce(model[1], train))
            heads = ['orig'] + args.lams + ([] if args.no_constrained else ['constrained'])
            for lam in heads:
                head = _clone(model[1]) if lam == 'orig' else adapt(model, train, test_x, anti, lam)
                with torch.no_grad():
                    acc = lambda x, y: float((head(x).argmax(1) == y).float().mean())
                    r = dict(test_in=acc(fin, test_in[1]), test_out=acc(fout, test_out[1]),
                             train_val=float(np.mean([acc(x, y) for x, y in val])),
                             agree_erm=float((head(fin).argmax(1) == anti[:n_in]).float().mean()),
                             d_train_loss=(float(train_ce(head, train)) - ce0) / 100, erm_in=erm_in)
                results.setdefault((pick, lam), []).append(r)
            print(f'  trial {t} {pick}: done', flush=True)

    print(f'\n  mean over trials {trials} (%)  -- test IN is the number of the main tables')
    print(f'  {"model":8s} {"head":>12s} | {"test IN":>12s} {"test OUT":>9s} {"train val":>10s} '
          f'{"agree w/ ERM":>13s} {"d train loss":>13s}')
    rows = []
    for (pick, lam), rs in results.items():
        mean = {k: 100 * np.mean([r[k] for r in rs]) for k in rs[0]}
        std = 100 * np.std([r['test_in'] for r in rs])
        label = {'orig': 'original', 'flip': 'flip ERM', 'constrained': 'constrained'}.get(lam) or f'lam={lam:g}'
        print(f'  {pick:8s} {label:>12s} | {mean["test_in"]:6.1f} ± {std:3.1f} {mean["test_out"]:9.1f} '
              f'{mean["train_val"]:10.1f} {mean["agree_erm"]:13.1f} {mean["d_train_loss"]:+13.3f}')
        model_name = f'{pick}: {picks[pick]["algo"]} s{picks[pick]["seed"]}' if pick in picks else pick
        rows.append({'dataset': ds.name, 'model': model_name,
                     'head': label, **{k: round(v, 2) for k, v in mean.items()}, 'test_in_std': round(std, 2)})
    print(f'  (ERM consensus on test IN: {rows[-1]["erm_in"]:.1f}%; d train loss = training CE minus the original head\'s)')

    partial = '' if args.trials is None else '_trials' + '_'.join(map(str, trials))
    path = f'tables/tta_head_{re.sub(r"[^a-z0-9]+", "_", ds.name.lower()).strip("_")}{partial}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'saved {path}')


if __name__ == '__main__':
    main()
