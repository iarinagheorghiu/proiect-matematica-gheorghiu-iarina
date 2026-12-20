"""Factorizare nenegativa V ~ W H cu regulile multiplicative Lee & Seung (2001)."""

import numpy as np

EPS = 1e-12


def nmf(V, k, n_iter=2000, n_restarts=10, seed=0):
    """Minimizeaza ||V - WH||_F^2 cu W, H >= 0.

    Intoarce (W, H, istoricul obiectivului pentru cea mai buna repornire).
    """
    if (V < 0).any():
        raise ValueError("NMF cere o matrice nenegativa")
    rng = np.random.default_rng(seed)
    m, n = V.shape
    scale = np.sqrt(V.mean() / k)
    best = None
    for _ in range(n_restarts):
        W = rng.uniform(0.1, 1.0, (m, k)) * scale
        H = rng.uniform(0.1, 1.0, (k, n)) * scale
        history = []
        for _ in range(n_iter):
            H *= (W.T @ V) / (W.T @ W @ H + EPS)
            W *= (V @ H.T) / (W @ H @ H.T + EPS)
            history.append(np.linalg.norm(V - W @ H, "fro") ** 2)
        if best is None or history[-1] < best[2][-1]:
            best = (W, H, history)
    W, H, history = best
    # Normalizare: fiecare semnatura (linie din H) are norma 1, energia trece in W.
    norms = np.linalg.norm(H, axis=1) + EPS
    return W * norms, H / norms[:, None], np.array(history)
