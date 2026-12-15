"""
Label-free scores for model selection, and the registry of selection methods.

seed_metrics(ds, algo) returns {hparam seed: {score key: value}} for one algorithm (trial-averaged).
METHODS lists how each table column selects a seed from those values (see core/selection.py):

  'max' / 'min'  pick the highest / lowest score
  'similar'      regime-aware, higher = more like ERM: most like ERM if the ACL is positive, least if negative
  'distance'     regime-aware, higher = less like ERM (the mirror image)
  'cra_tv'       training-domain validation if the ACL is positive, least like ERM if negative

To add a method: write a scoring function (per seed in PER_SEED, or per algorithm in seed_metrics)
and add one Method line.
"""
from collections import namedtuple

import numpy as np
import ot
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import euclidean_distances

from .stats import entropy

Method = namedtuple('Method', 'column key rule')
METHODS = [
    Method('ATC', 'atc', 'max'),            # Garg et al. 2022
    Method('DOC', 'doc', 'max'),            # Guillory et al. 2021
    Method('Nuc', 'nuc_norm', 'max'),
    Method('MDE', 'mde', 'max'),            # Peng et al. 2024
    Method('Dsp', 'dispersion', 'max'),
    Method('Agr', 'agreement', 'max'),      # agreement with the other seeds of the same algorithm
    Method('TV', 'trainval', 'max'),        # training-domain validation (DomainBed)
    Method('MMD', 'mmd', 'distance'),
    Method('Wass', 'wass', 'distance'),
    Method('PAD', 'pad', 'distance'),
    Method('Est', 'est_acc', 'max'),        # ours: ERM-referenced estimated test accuracy (core/acl.py)
    Method('CrA', 'crossagr', 'similar'),   # ours: agreement with the ERM seeds on the test env
    Method('CrA-TV', 'crossagr', 'cra_tv'),  # ours
    # ours restricted to seeds that are at least as good as random guessing in-distribution: training-validation acc >= 1 / n_classes
    Method('Est-f', 'est_acc_f', 'max'),
    Method('CrA-f', 'crossagr_f', 'similar'),
    Method('CrA-TV-f', 'crossagr_f', 'cra_tv'),
]
ENTROPY_FILTER = 0.9     # distance scores skip seeds whose test entropy is >= 0.9 x their algorithm's maximum


# ---------------------------------------------------------------- confidence / prediction-matrix scores

def atc_threshold(val_probs, val_acc):
    """Confidence threshold above which the fraction of validation images equals the validation accuracy."""
    k = max(1, min(len(val_probs), int(round(len(val_probs) * float(val_acc)))))
    return float(np.sort(val_probs.max(axis=1))[::-1][k - 1])


def atc(test, val):
    """Average Thresholded Confidence, per trial then averaged."""
    return float(np.mean([(test[t].max(1) > atc_threshold(*val[t])).mean() for t in val])) if val else None


def doc(test, val):
    """Difference of Confidences: predicted test accuracy = validation accuracy - (validation confidence -
    test confidence), per trial then averaged."""
    if not val:
        return None
    return float(np.mean([acc - (p.max(1).mean() - test[t].max(1).mean()) for t, (p, acc) in val.items()]))


def nuclear_norm(probs):
    return float(np.linalg.norm(probs, 'nuc') / len(probs))


def mde(probs, T=1.0):
    """Meta-distribution energy, as a score: minus the mean energy E(x) = -T log sum_k exp(p_k(x) / T)
    (higher = more confident). NOTE: computed on softmax probabilities, not logits (only those were saved)."""
    return float(np.mean(T * np.log(np.sum(np.exp(probs / T), axis=1))))


def dispersion(probs):
    """Mean distance of the predicted-class centroids from the global centroid, on softmax outputs."""
    pseudo, centroid = probs.argmax(1), probs.mean(0)
    d = [np.linalg.norm(probs[pseudo == c].mean(0) - centroid) for c in range(probs.shape[1]) if (pseudo == c).any()]
    return float(np.mean(d)) if d else 0.0


PER_SEED = {   # key: f(test probs by trial, (validation probs, validation accuracy) by trial)
    'atc': atc,
    'doc': doc,
    'entropy': lambda test, val: entropy(np.vstack(list(test.values()))),
    'nuc_norm': lambda test, val: nuclear_norm(np.vstack(list(test.values()))),
    'mde': lambda test, val: mde(np.vstack(list(test.values()))),
    'dispersion': lambda test, val: dispersion(np.vstack(list(test.values()))),
}


# ---------------------------------------------------------------- distribution distances to ERM

def _subsample(X, max_n=2000, seed=87):
    if X.shape[0] > max_n:
        X = X[np.random.default_rng(seed).choice(X.shape[0], max_n, replace=False)]
    return X


def mmd(X, Y):
    """RBF-kernel maximum mean discrepancy, averaged over bandwidths sigma/2, sigma, 2 sigma (median heuristic)."""
    X, Y = _subsample(X), _subsample(Y)
    sq = euclidean_distances(np.vstack([X, Y]), squared=True)
    sigma = max(float(np.median(np.sqrt(sq[np.triu_indices(len(sq), k=1)]))), 1e-6)
    n = len(X)
    total = 0.0
    for s in (sigma / 2, sigma, sigma * 2):
        K = np.exp(-sq / (2 * s ** 2))
        total += float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())
    return max(total / 3, 0.0)


def wasserstein(X, Y, n_iters=1000, reg=0.05):
    """Sinkhorn (entropic) Wasserstein distance, Euclidean cost, uniform weights."""
    X, Y = _subsample(X, 1000), _subsample(Y, 1000)
    M = ot.dist(X, Y, metric='euclidean')
    scale = M.max()
    if scale <= 0:
        return 0.0
    cost = ot.sinkhorn2(np.full(len(X), 1 / len(X)), np.full(len(Y), 1 / len(Y)), M / scale, reg, numItermax=n_iters)
    return float(max(cost, 0.0) * scale)


def pad(X, Y, n_iters=1000):
    """Proxy A-distance 2 (1 - 2 err) of a linear classifier separating X from Y."""
    X, Y = _subsample(X), _subsample(Y)
    data, labels = np.vstack([X, Y]), np.r_[np.zeros(len(X)), np.ones(len(Y))]
    err = 1.0 - LogisticRegression(max_iter=n_iters).fit(data, labels).score(data, labels)
    return float(max(0.0, 2.0 * (1.0 - 2.0 * err)))


DISTANCES = {'mmd': mmd, 'wass': wasserstein, 'pad': pad}


def _low_entropy(metrics):
    """Seeds whose test entropy is below ENTROPY_FILTER x the largest one of their algorithm."""
    top = max(max(d['entropy'] for d in metrics.values()), 1e-6)
    return [s for s, d in metrics.items() if d['entropy'] / top < ENTROPY_FILTER]


# ---------------------------------------------------------------- all scores of one algorithm

def seed_metrics(ds, algo, erm=None, est_acc=None):
    """{seed: scores} for every hparam seed of `algo`, plus its accuracies (grading only).
    erm: seed_metrics of ERM (needed for the distances to ERM); est_acc: {(algo, seed): estimate}."""
    metrics, test_probs = {}, {}
    for m in (m for m in ds.models if m['algo'] == algo):
        s = m['seed']
        test = {t: p for t in ds.trials if (p := ds.probs(algo, s, t, ds.test_env)) is not None}
        if not test:
            continue
        val = {}
        for t in test:
            run = ds.runs(algo, s, t)
            parts = [(ds.probs(algo, s, t, e), run[0][f'env{e}_out_acc']) for e in ds.train_envs] if run else []
            parts = [(p, a) for p, a in parts if p is not None]
            if parts:
                val[t] = (np.vstack([p for p, _ in parts]), float(np.mean([a for _, a in parts])))
        test_probs[s] = test
        metrics[s] = {key: f(test, val) for key, f in PER_SEED.items()}
        metrics[s].update(trainval=m['id_acc'], oracle=m['ood_acc'], oracle_std=m['ood_std'],
                          test_in=m['test_in'], test_in_std=m['test_in_std'],
                          est_acc=(est_acc or {}).get((algo, s)))

    # Agr: agreement with the other seeds of this algorithm, within each trial
    for s in metrics:
        agr = [np.mean([(test_probs[s][t].argmax(1) == test_probs[o][t].argmax(1)).mean()
                        for o in metrics if o != s and t in test_probs[o]])
               for t in test_probs[s] if sum(t in test_probs[o] for o in metrics) >= 2]
        metrics[s]['agreement'] = float(np.mean(agr)) if agr else None

    # CrA: agreement with the ERM seeds on the test env (ERM seeds: with the OTHER ERM seeds)
    erm_seeds = [m['seed'] for m in ds.models if m['algo'] == 'ERM']
    for s in metrics:
        agr = [(p == q).mean() for t in ds.trials
               if (p := ds.preds(algo, s, t, ds.test_env)) is not None
               for r in erm_seeds if not (algo == 'ERM' and r == s)
               if (q := ds.preds('ERM', r, t, ds.test_env)) is not None]
        metrics[s]['crossagr'] = float(np.mean(agr)) if agr else None

    # filtered copies of our scores: seeds below random guessing in-distribution (1 / n_classes) are not eligible
    eligible = {s for s, d in metrics.items() if d['trainval'] >= 1 / ds.n_classes}
    for s in metrics:
        metrics[s]['crossagr_f'] = metrics[s]['crossagr'] if s in eligible else None
        metrics[s]['est_acc_f'] = metrics[s]['est_acc'] if s in eligible else None

    # MMD / Wass / PAD: test softmax of each low-entropy seed vs the pooled softmax of ERM's low-entropy seeds
    for s in metrics:
        metrics[s]['_test_probs'] = np.vstack(list(test_probs[s].values()))
    if algo != 'ERM' and erm:
        pool = np.vstack([erm[s]['_test_probs'] for s in _low_entropy(erm)])
        for s in _low_entropy(metrics):
            metrics[s].update({k: f(metrics[s]['_test_probs'], pool) for k, f in DISTANCES.items()})
    return metrics


def all_seed_metrics(ds, est_acc=None):
    """{algo: seed_metrics}, ERM first (the distances need it)."""
    out = {}
    for algo in ds.algos:
        out[algo] = seed_metrics(ds, algo, erm=out.get('ERM'), est_acc=est_acc)
    return out
