"""Robust PCA: min ||L||_* + lambda ||S||_1  s.t.  A = L + S, rezolvat prin IALM.

Algoritmul urmeaza Lin, Chen & Ma (2010), "The Augmented Lagrange Multiplier
Method for Exact Recovery of Corrupted Low-Rank Matrices", Algoritmul 5.
"""

import numpy as np

from .algebra import soft_threshold, svt


def rpca_ialm(A, lam=None, tol=1e-7, max_iter=1000, rho=1.5):
    """Intoarce (L, S, info) cu A = L + S, L de rang redus si S rara."""
    m, n = A.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))
    norm_fro = np.linalg.norm(A, "fro")
    norm_two = np.linalg.norm(A, 2)
    # Initializarea dualului: Y_0 = A / J(A), J(A) = max(||A||_2, ||A||_inf / lambda).
    Y = A / max(norm_two, np.abs(A).max() / lam)
    mu = 1.25 / norm_two
    mu_bar = mu * 1e7
    L = np.zeros_like(A)
    S = np.zeros_like(A)
    rank = 0
    for it in range(1, max_iter + 1):
        L, rank = svt(A - S + Y / mu, 1.0 / mu)
        S = soft_threshold(A - L + Y / mu, lam / mu)
        Z = A - L - S
        Y = Y + mu * Z
        mu = min(rho * mu, mu_bar)
        residual = np.linalg.norm(Z, "fro") / norm_fro
        if residual < tol:
            break
    return L, S, {"iter": it, "rank": rank, "residual": residual, "lambda": lam}


def stable_pcp(A, sigma, lam=None, n_iter=300, tol=1e-7):
    """Stable PCP (Zhou et al., 2010), forma penalizata, pentru A = L + S + E cu E dens:

        min_{L,S} ||L||_* + lam ||S||_1 + 1/(2 tau) ||A - L - S||_F^2

    cu tau = (sqrt(m) + sqrt(n)) sigma, ordinul normei spectrale a zgomotului gaussian.
    Rezolvata prin minimizare exacta pe blocuri (L, apoi S); termenii nenetezi sunt
    separabili pe blocuri, deci iteratia converge (Tseng, 2001).
    """
    m, n = A.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))
    tau = (np.sqrt(m) + np.sqrt(n)) * sigma
    S = np.zeros_like(A)
    L = np.zeros_like(A)
    for it in range(1, n_iter + 1):
        L_old = L
        L, rank = svt(A - S, tau)
        S = soft_threshold(A - L, lam * tau)
        if np.linalg.norm(L - L_old) <= tol * np.linalg.norm(A):
            break
    return L, S, {"iter": it, "rank": rank, "lambda": lam, "tau": tau}
