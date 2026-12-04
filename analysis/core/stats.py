"""Small statistics shared by every analysis: probit lines, agreement, entropy, rank correlation."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import linregress, pearsonr, spearmanr

EPS = 1e-6


def probit(x, eps=EPS):
    return ndtri(np.clip(np.asarray(x, dtype=float), eps, 1 - eps))


def fit_line(x, y):
    """Least-squares line probit(y) = slope * probit(x) + intercept, and Pearson R in probit space.
    The accuracy-on-the-line / agreement-on-the-line fit."""
    px, py = probit(x), probit(y)
    reg = linregress(px, py)
    R, p_value = pearsonr(px, py)
    return dict(slope=float(reg.slope), intercept=float(reg.intercept), R=float(R),
                p_value=float(p_value), std_error=float(reg.stderr), n=len(px))


def agreement_matrix(stack, n_classes):
    """(models, images) predicted classes -> (models, models) fraction of images where two models agree."""
    onehot = np.eye(n_classes, dtype=np.float32)[stack].reshape(len(stack), -1)
    return onehot @ onehot.T / stack.shape[1]


def entropy(probs):
    """Mean Shannon entropy of (images, classes) predicted distributions."""
    return float(-np.sum(probs * np.log(probs + 1e-8), axis=1).mean())


def spearman(x, y):
    return float(spearmanr(x, y).statistic)
