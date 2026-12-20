"""Operatii tensoriale: desfasurare, produs n-mod, HOSVD (De Lathauwer et al., 2000).

Conventie: unfold(X, n) aduce modul n pe linii, iar celelalte moduri, in ordinea
lor naturala, se aranjeaza pe coloane (ordine C). fold este inversa exacta.
"""

import numpy as np


def unfold(X, n):
    return np.moveaxis(X, n, 0).reshape(X.shape[n], -1)


def fold(M, n, shape):
    rest = [s for i, s in enumerate(shape) if i != n]
    return np.moveaxis(M.reshape([shape[n], *rest]), 0, n)


def mode_product(X, M, n):
    """Produsul n-mod Y = X x_n M, cu Y_(n) = M X_(n)."""
    shape = list(X.shape)
    shape[n] = M.shape[0]
    return fold(M @ unfold(X, n), n, shape)


def hosvd(X, ranks=None):
    """HOSVD (trunchiat daca se dau rangurile). Intoarce (G, [U_1, ..., U_N], spectre)."""
    if ranks is None:
        ranks = X.shape
    factors, spectra = [], []
    for n, r in enumerate(ranks):
        U, s, _ = np.linalg.svd(unfold(X, n), full_matrices=False)
        factors.append(U[:, :r])
        spectra.append(s)
    G = X
    for n, U in enumerate(factors):
        G = mode_product(G, U.T, n)
    return G, factors, spectra


def tucker_to_tensor(G, factors):
    X = G
    for n, U in enumerate(factors):
        X = mode_product(X, U, n)
    return X
