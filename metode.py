"""Metodele din Cursul 9, scrise pas cu pas cu numpy."""

import numpy as np


def pca(X, k):
    """PCA prin SVD, ca in curs (Pasii 2-4 de la Eigenfaces).

    X are cate o observatie pe fiecare linie. Intoarce media, primele k
    componente principale (coloanele lui V_k) si rata variantei explicate.
    """
    mu = X.mean(axis=0)                      # vectorul mediu
    Xc = X - mu                              # centrarea datelor
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    evr = s ** 2 / np.sum(s ** 2)            # rata variantei explicate
    return mu, Vt[:k].T, evr


def proiecteaza_si_reconstruieste(x, mu, Vk):
    """Pasii 5 si 7: z = V_k^T (x - mu), apoi x_hat = mu + V_k z."""
    z = Vk.T @ (x - mu)
    return mu + Vk @ z


def aproximare_rang_k(A, k):
    """Cea mai buna aproximare de rang k (Teorema Eckart-Young-Mirsky)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k]


def prag_moale(X, prag):
    """Micsoreaza fiecare element spre 0 cu 'prag' (elementele mici devin exact 0)."""
    return np.sign(X) * np.maximum(np.abs(X) - prag, 0)


def prag_valori_singulare(X, prag):
    """Acelasi lucru, dar aplicat valorilor singulare: rangul matricei scade."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return U @ np.diag(prag_moale(s, prag)) @ Vt


def robust_pca(D, iteratii=500):
    """Robust PCA: D = L + S, cu L de rang mic si S cu multe zerouri.

    Rezolva min ||L||_* + lambda ||S||_1 cu L + S = D prin algoritmul IALM
    (Lin, Chen, Ma, 2010), cu lambda = 1 / sqrt(max(m, n)).
    """
    lam = 1 / np.sqrt(max(D.shape))
    Y = D / max(np.linalg.norm(D, 2), np.abs(D).max() / lam)
    mu = 1.25 / np.linalg.norm(D, 2)
    S = np.zeros_like(D)
    for _ in range(iteratii):
        L = prag_valori_singulare(D - S + Y / mu, 1 / mu)
        S = prag_moale(D - L + Y / mu, lam / mu)
        Y = Y + mu * (D - L - S)
        mu = mu * 1.5
        if np.linalg.norm(D - L - S) < 1e-7 * np.linalg.norm(D):
            break
    return L, S


def separa_cu_pseudoinversa(S, semnaturi):
    """Pe fiecare pixel rezolva s = M a in sensul celor mai mici patrate: a = M^+ s.

    S: imaginile pe secvente, cu ultima axa = secventa.
    semnaturi: lista de vectori (cate unul pentru fiecare tesut), coloanele lui M.
    """
    M = np.column_stack(semnaturi)
    M_plus = np.linalg.pinv(M)
    pixeli = S.reshape(-1, S.shape[-1])          # fiecare linie = un pixel
    a = pixeli @ M_plus.T                         # a = M^+ s pentru toti pixelii
    return a.reshape(*S.shape[:-1], len(semnaturi))
