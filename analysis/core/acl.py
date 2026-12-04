"""
OUR METHOD - ERM-referenced estimate of accuracy-on-the-line (ACL), without test labels.

  1. ERM consensus: per image, the class most ERM seeds predict (same trial = same images).
  2. c(e): how much the model pool disagrees with that consensus on env e, averaged over trials.
     Needs no labels, so it is computed on the unlabeled test env too.
  3. Per model, a least-squares line in RAW accuracy against c through its training envs
     (two envs: the exact line through both points).
  4. Read each line at c(test), clip to [0, 1]: the model's estimated test accuracy.
  5. The estimated ACL is the probit line of these estimates against ID accuracy; its sign is the regime.

Exact when every env is a mixture of fixed groups whose weights vary along one line (ColoredMNIST);
a heuristic otherwise. Baseline: agl_line, agreement-on-the-line (Baek et al.).
"""
import numpy as np

from .stats import agreement_matrix, fit_line


def erm_consensus(stack, is_erm, n_classes):
    """(models, images) predictions -> per image, the majority class of the ERM rows (ties: lowest class)."""
    erm = stack[is_erm]
    return np.stack([(erm == k).sum(0) for k in range(n_classes)]).argmax(0)


def disagreement(stack, is_erm, n_classes):
    """Per image: fraction of the pool that disagrees with the ERM consensus."""
    return (stack != erm_consensus(stack, is_erm, n_classes)).mean(0)


def env_coordinate(ds, models, env, split='out'):
    """c(env): disagreement with the ERM consensus, averaged over images, models and trials."""
    is_erm = np.array([m['algo'] == 'ERM' for m in models])
    return float(np.mean([disagreement(ds.stack(models, t, env, split), is_erm, ds.n_classes).mean()
                          for t in ds.trials]))


def extrapolate(train_accs, c_train, c_test):
    """train_accs (models, envs) and c_train (envs): per-model least-squares line acc vs c, read at c_test.
    Returns (estimate clipped to [0, 1], unclipped estimate)."""
    c_train = np.asarray(c_train, dtype=float)
    dc = c_train - c_train.mean()
    slope = (train_accs - train_accs.mean(1, keepdims=True)) @ dc / (dc @ dc)
    raw = train_accs.mean(1) + slope * (c_test - c_train.mean())
    return np.clip(raw, 0, 1), raw


def estimate_acl(ds):
    """True ACL (test IN labels, grading only) and the label-free estimated ACL over all of ds.models."""
    models, complete = ds.models, ds.complete()
    c_train = np.array([env_coordinate(ds, complete, e) for e in ds.train_envs])
    c_test = env_coordinate(ds, complete, ds.test_env)
    est, raw = extrapolate(np.stack([m['train_accs'] for m in models]), c_train, c_test)
    id_acc = np.array([m['id_acc'] for m in models])
    test_in = np.array([m['test_in'] for m in models])
    true, estimated = fit_line(id_acc, test_in), fit_line(id_acc, est)
    return dict(models=models, id_acc=id_acc, test_in=test_in, est=est, raw=raw, c_train=c_train, c_test=c_test,
                true_slope=true['slope'], true_R=true['R'], est_slope=estimated['slope'], est_R=estimated['R'],
                true_slope_out=fit_line(id_acc, [m['ood_acc'] for m in models])['slope'],
                mae=float(np.mean(np.abs(est - test_in))),
                est_acc={(m['algo'], m['seed']): float(e) for m, e in zip(models, est)})


def regime_of(slope):
    """Negative ACL: DG can beat ERM ('well-specified'); positive: trust ID accuracy ('misspecified')."""
    return 'well-specified' if slope < 0 else 'misspecified'


def agl_line(ds, models=None):
    """Agreement-on-the-line (Baek et al.): probit line of test agreement vs ID agreement over all pairs of
    configurations (pairs compared within a trial, averaged over trials). Its slope and intercept are
    AGL's predicted ACL line. No labels needed."""
    models = models or ds.models
    agree = lambda env, t: agreement_matrix(ds.stack(models, t, env), ds.n_classes)
    agr_id = np.mean([np.mean([agree(e, t) for e in ds.train_envs], axis=0) for t in ds.trials], axis=0)
    agr_test = np.mean([agree(ds.test_env, t) for t in ds.trials], axis=0)
    pairs = np.triu_indices(len(models), k=1)
    line = fit_line(agr_id[pairs], agr_test[pairs])
    return line['slope'], line['intercept']
