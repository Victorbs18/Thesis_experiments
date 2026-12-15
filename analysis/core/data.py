"""
Dataset registry and access to the saved sweep outputs (records.json, per-image predictions, labels).

    ds = Dataset('PACS CLIP (env0)')
    ds.models                      one dict per configuration (algorithm x hparam seed), accuracies averaged
                                   over trials: algo, seed, train_accs, id_acc, ood_acc, test_in, ...
    ds.preds(algo, seed, t, env)   per-image predicted classes of one run (None if not saved)
    ds.stack(models, t, env)       the same for many models, stacked (models, images)
    ds.labels(t, env)              true labels of those images (grading only)

env is an environment index; split='in' selects the 80% IN split (saved for the test env only).
"""
import json
import os
import sys
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALGOS = ['ERM', 'IRM', 'VREx', 'GroupDRO', 'CORAL', 'DANN']
PACS_DATA_DIR = 'C:/Users/Usuario/Downloads/pacs_data/pacs_data'
PACS_CLASSES = ['dog', 'elephant', 'giraffe', 'guitar', 'horse', 'house', 'person']


def _cfg(results, test_env, n_envs, dtype, classes):
    return dict(records_path=f'{results}/records.json', preds_dir=f'{results}/models',
                test_env=test_env, n_envs=n_envs, dtype=dtype, class_names=classes)


CONFIGS = {   # name -> where the sweep outputs are and what the dataset looks like
    'ColoredMNIST per-trial vast (env2)': _cfg('results_night/coloredmnist/test_env2/cnn/random_pertrial', 2, 3,
                                               'coloredmnist', ['y=0 (label<5)', 'y=1 (label>=5)']),
    'RotatedMNIST per-trial (env5)': _cfg('results_night/rotatedmnist/test_env5/cnn/random_pertrial', 5, 6,
                                          'rotatedmnist', [str(d) for d in range(10)]),
    'ACSIncome (env9 MI)': _cfg('results/acsincome/test_env9/cnn/random', 9, 10, 'acsincome',
                                ['income<50k', 'income>=50k']),
    'ACSIncome per-trial (env9 MI)': _cfg('results/acsincome/test_env9/cnn/random_pertrial', 9, 10, 'acsincome',
                                          ['income<50k', 'income>=50k']),
    'ACSIncome one-hot (env9 MI)': _cfg('results/acsincomeonehot/test_env9/cnn/random_pertrial', 9, 10, 'acsincome',
                                        ['income<50k', 'income>=50k']),
    'PACS ResNet50 (env0)': _cfg('results/pacs/test_env0/resnet50/random', 0, 4, 'pacs', PACS_CLASSES),
    'PACS ResNet50 (env1)': _cfg('results/pacs/test_env1/resnet50/random', 1, 4, 'pacs', PACS_CLASSES),
    'PACS CLIP (env0)': _cfg('results/pacs/test_env0/clip/random', 0, 4, 'pacs', PACS_CLASSES),
    'PACS CLIP (env1)': _cfg('results/pacs/test_env1/clip/random', 1, 4, 'pacs', PACS_CLASSES),
}
DATASETS = [n for n, c in CONFIGS.items() if os.path.exists(os.path.join(ROOT, c['records_path']))]   # sweeps on disk


class Dataset:
    def __init__(self, name):
        cfg = CONFIGS[name]
        self.name, self.dtype, self.class_names = name, cfg['dtype'], cfg['class_names']
        self.n_classes = len(self.class_names)
        self.test_env, self.n_envs = cfg['test_env'], cfg['n_envs']
        self.train_envs = [e for e in range(self.n_envs) if e != self.test_env]
        self.preds_dir = os.path.join(ROOT, cfg['preds_dir'])
        with open(os.path.join(ROOT, cfg['records_path'])) as f:
            self.records = json.load(f)
        self.trials = sorted({r['args']['trial_seed'] for r in self.records})
        self.algos = [a for a in ALGOS if any(r['algorithm'] == a for r in self.records)]
        self.models = [self._model(a, s) for a in self.algos
                       for s in sorted({r['args']['hparams_seed'] for r in self.runs(a)})]

    # ------------------------------------------------------------------ records.json
    def runs(self, algo, seed=None, trial=None):
        """records.json entries of one algorithm (optionally one seed / one trial)."""
        return [r for r in self.records if r['algorithm'] == algo
                and (seed is None or r['args']['hparams_seed'] == seed)
                and (trial is None or r['args']['trial_seed'] == trial)]

    def _model(self, algo, seed):
        """One configuration, accuracies averaged over its trials (OUT = 20% split, IN = 80% split)."""
        runs = self.runs(algo, seed)
        mean = lambda key: float(np.mean([r[key] for r in runs]))
        std = lambda key: float(np.std([r[key] for r in runs]))
        train_accs = np.array([mean(f'env{e}_out_acc') for e in self.train_envs])
        test = f'env{self.test_env}'
        return dict(algo=algo, seed=seed, train_accs=train_accs, id_acc=train_accs.mean(),
                    ood_acc=mean(f'{test}_out_acc'), ood_std=std(f'{test}_out_acc') if len(runs) > 1 else 0.0,
                    test_in=mean(f'{test}_in_acc'), test_in_std=std(f'{test}_in_acc'))

    # ------------------------------------------------------------------ per-image files
    def _file(self, algo, seed, trial, env, split, kind):
        tag = '_in' if split == 'in' else ''
        path = os.path.join(self.preds_dir, f'{algo}_hpseed{seed}_trial{trial}_env{env}{tag}_{kind}.npy')
        return np.load(path) if os.path.exists(path) else None

    def preds(self, algo, seed, trial, env, split='out'):
        return self._file(algo, seed, trial, env, split, 'preds')

    def probs(self, algo, seed, trial, env, split='out'):
        p = self._file(algo, seed, trial, env, split, 'probs')
        return None if p is None else p.astype(np.float32)

    def stack(self, models, trial, env, split='out'):
        """(models, images) predicted classes; every model must have the file."""
        return np.stack([self.preds(m['algo'], m['seed'], trial, env, split) for m in models])

    def complete(self, models=None):
        """Models whose predictions are saved for every trial and every env."""
        return [m for m in (models or self.models)
                if all(self.preds(m['algo'], m['seed'], t, e) is not None
                       for t in self.trials for e in range(self.n_envs))]

    def _meta(self, trial, env, split, kind):
        """Per-trial file (per-trial splits), else the shared file (single split), else None."""
        tag = '_in' if split == 'in' else ''
        for name in (f'env{env}_trial{trial}{tag}_{kind}.npy', f'env{env}{tag}_{kind}.npy'):
            path = os.path.join(self.preds_dir, name)
            if os.path.exists(path):
                return np.load(path)
        return None

    def labels(self, trial, env, split='out'):
        """True labels (grading only). PACS runs saved none: the test env's OUT labels are rebuilt."""
        y = self._meta(trial, env, split, 'labels')
        if y is None and self.dtype == 'pacs' and env == self.test_env and split == 'out':
            y = _rebuild_pacs_labels(env)
        return y

    def labels_source(self, trial):
        if os.path.exists(os.path.join(self.preds_dir, f'env{self.test_env}_trial{trial}_labels.npy')):
            return 'saved per-trial label files'
        if os.path.exists(os.path.join(self.preds_dir, f'env{self.test_env}_labels.npy')):
            return 'saved label file'
        return 'labels rebuilt from the dataset (none were saved)'

    def colors(self, trial, env, split='out'):
        """ColoredMNIST only: color channel of each image."""
        return self._meta(trial, env, split, 'colors')


@lru_cache(maxsize=None)
def _rebuild_pacs_labels(env, holdout=0.2):
    """The 20% OUT split exactly as training made it: ImageFolder order, permutation with seed 0."""
    from torchvision.datasets import ImageFolder
    domains = sorted(f.name for f in os.scandir(PACS_DATA_DIR) if f.is_dir())
    labels = np.array(ImageFolder(os.path.join(PACS_DATA_DIR, domains[env])).targets)
    perm = np.random.RandomState(0).permutation(len(labels))
    return labels[perm[:int(len(labels) * holdout)]]


def add_repo_to_path():
    """For scripts that need src/ or DomainBed/ (dataset loaders)."""
    for p in (ROOT, os.path.join(ROOT, 'DomainBed')):
        if p not in sys.path:
            sys.path.insert(0, p)
