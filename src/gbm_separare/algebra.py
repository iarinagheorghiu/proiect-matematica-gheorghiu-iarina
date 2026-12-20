"""Instrumente de algebra liniara: SVD trunchiat, pseudoinversa, operatori proximali."""

import numpy as np


def truncated_svd(A, k):
    """Aproximarea optima de rang k (Eckart-Young-Mirsky): A_k = U_k S_k V_k^T."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]


def pinv(A, rtol=None):
    """Pseudoinversa Moore-Penrose prin SVD: A^+ = V S^+ U^T."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if rtol is None:
        rtol = max(A.shape) * np.finfo(float).eps
    keep = s > rtol * s[0] if s.size else s > 0
    s_inv = np.zeros_like(s)
    s_inv[keep] = 1.0 / s[keep]
    return (Vt.T * s_inv) @ U.T


def soft_threshold(X, tau):
    """Operatorul proximal al lui tau*||.||_1: sign(x) max(|x| - tau, 0)."""
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)


def svt(X, tau):
    """Singular Value Thresholding, operatorul proximal al lui tau*||.||_*.

    Intoarce matricea si rangul ei.
    """
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s = np.maximum(s - tau, 0.0)
    r = int(np.count_nonzero(s))
    return (U[:, :r] * s[:r]) @ Vt[:r], r
