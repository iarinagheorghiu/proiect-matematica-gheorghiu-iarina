"""Metrici de evaluare a separarii."""

import numpy as np
from scipy.stats import rankdata


def rel_error(estimate, truth):
    """||X_est - X||_F / ||X||_F."""
    return float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))


def auc(scores, labels):
    """Aria sub curba ROC, prin statistica Mann-Whitney."""
    scores, labels = np.ravel(scores), np.ravel(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def cosine(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def separability(signatures):
    """sigma_min al matricei semnaturilor normalizate pe coloane.

    Este inversul factorului de amplificare a erorii la demixarea prin
    pseudoinversa (Propozitia din raport): 0 inseamna neidentificabil.
    """
    M = np.column_stack([s / np.linalg.norm(s) for s in signatures])
    sv = np.linalg.svd(M, compute_uv=False)
    # sigma_K = min ||Mx|| pe ||x|| = 1; este 0 cand K > P (nucleu netrivial).
    return float(sv[-1]) if sv.size == M.shape[1] else 0.0


def rayleigh_sigma(background):
    """Estimeaza sigma din voxelii fara semnal: magnitudinea e Rayleigh, E|x|^2 = 2 sigma^2."""
    return float(np.sqrt(np.mean(np.asarray(background) ** 2) / 2))
