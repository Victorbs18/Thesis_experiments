"""
Label-free shift signals for the test env, each normalised by its spread across the training envs:

  covariate  P(X): L2 distance between mean pixel vectors of two envs (model-free; RotatedMNIST / PACS only)
  label      P(Y): Jensen-Shannon divergence between ERM's predicted class frequencies on two envs
  concept    P(Y|X): mutual information H(mean softmax over ERM seeds) - mean H(softmax), within a trial

normalised = (test value - mean over training envs) / their std, clipped at 0
(0 = no more shift than between training envs).

Run from the repo root:  python analysis/shift_detection.py [--dataset NAME ...]
"""
import argparse
import os
from itertools import combinations

import numpy as np

from core.data import DATASETS, PACS_DATA_DIR, ROOT, Dataset, add_repo_to_path
from core.stats import entropy


def pixel_mean(ds, env, n_samples=1000):
    """Mean pixel value per channel over a random subset of the env's images (no labels). None if unavailable."""
    from torchvision import transforms
    if ds.dtype == 'rotatedmnist':
        add_repo_to_path()
        from domainbed.datasets import RotatedMNIST
        images = RotatedMNIST(os.path.join(ROOT, 'data'), test_envs=[env], hparams={}).datasets[env]
    elif ds.dtype == 'pacs':
        from torchvision.datasets import ImageFolder
        domains = sorted(f.name for f in os.scandir(PACS_DATA_DIR) if f.is_dir())
        images = ImageFolder(os.path.join(PACS_DATA_DIR, domains[env]), transform=transforms.ToTensor())
    else:
        return None      # ColoredMNIST is generated at train time; ACSIncome is tabular
    idx = np.random.default_rng(42).choice(len(images), min(len(images), n_samples), replace=False)
    to_tensor = transforms.ToTensor()
    pix = []
    for i in idx:
        img = images[i][0]
        img = img if hasattr(img, 'numpy') else to_tensor(img)
        pix.append(img.numpy().reshape(img.shape[0], -1).mean(1))
    return np.mean(pix, axis=0)


def erm_runs(ds):
    return [(m['seed'], t) for m in ds.models if m['algo'] == 'ERM' for t in ds.trials]


def class_frequencies(ds, env):
    preds = np.concatenate([p for s, t in erm_runs(ds) if (p := ds.preds('ERM', s, t, env)) is not None])
    return np.array([(preds == c).mean() for c in range(ds.n_classes)])


def js_divergence(p, q, eps=1e-10):
    m = 0.5 * (p + q)
    return float(max(0.5 * np.sum(p * np.log((p + eps) / (m + eps))) + 0.5 * np.sum(q * np.log((q + eps) / (m + eps))), 0))


def mutual_information(ds, env):
    """ERM seeds' disagreement beyond their own uncertainty, on the same images (one trial), averaged."""
    values = []
    for t in ds.trials:
        probs = [p for m in ds.models if m['algo'] == 'ERM'
                 if (p := ds.probs('ERM', m['seed'], t, env)) is not None]
        if len(probs) >= 2:
            values.append(entropy(np.mean(probs, axis=0)) - np.mean([entropy(p) for p in probs]))
    return float(max(np.mean(values), 0)) if values else None


def normalise(value, baseline):
    if value is None or not baseline:
        return value
    mu, sd = float(np.mean(baseline)), float(np.std(baseline))
    return float(value / max(mu, 1e-8)) if sd < 1e-8 else float(max((value - mu) / sd, 0.0))


def shifts(ds):
    tr, te = ds.train_envs, ds.test_env
    pix = {e: pixel_mean(ds, e) for e in tr + [te]}
    freq = {e: class_frequencies(ds, e) for e in tr + [te]}
    cov = lambda a, b: None if pix[a] is None else float(np.linalg.norm(pix[a] - pix[b]) / max(np.linalg.norm(pix[a]), 1e-6))
    signals = {
        'covariate': ([cov(a, b) for a, b in combinations(tr, 2)], [cov(a, te) for a in tr]),
        'label': ([js_divergence(freq[a], freq[b]) for a, b in combinations(tr, 2)],
                  [js_divergence(freq[a], freq[te]) for a in tr]),
        'concept': ([mutual_information(ds, e) for e in tr], [mutual_information(ds, te)]),
    }
    out = {}
    for name, (base, test) in signals.items():
        base = [v for v in base if v is not None]
        test = [v for v in test if v is not None]
        raw = float(np.mean(test)) if test else None
        out[name] = dict(raw=raw, norm=normalise(raw, base), base=base)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', nargs='+', default=DATASETS, choices=DATASETS)
    args = parser.parse_args()
    for name in args.dataset:
        result = shifts(Dataset(name))
        f = lambda v: f'{v:.4f}' if v is not None else '   -  '
        print(f'\n{name}\n  {"signal":10s} {"raw":>8s} {"normalised":>11s}  training-env baseline')
        for sig, r in result.items():
            base = f'mean {np.mean(r["base"]):.4f} std {np.std(r["base"]):.4f}' if r['base'] else '-'
            print(f'  {sig:10s} {f(r["raw"]):>8s} {f(r["norm"]):>11s}  {base}')
        scored = {k: r['norm'] for k, r in result.items() if r['norm'] is not None}
        print(f'  dominant: {max(scored, key=scored.get) if scored else "undetermined"}')


if __name__ == '__main__':
    main()
