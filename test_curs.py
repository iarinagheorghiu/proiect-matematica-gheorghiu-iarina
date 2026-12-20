"""Verificam codul pe exemplele numerice din Cursul 9.

Rulare:  python -m pytest
"""

import numpy as np

from metode import aproximare_rang_k, pca, robust_pca, separa_cu_pseudoinversa


def test_exemplul_1_si_2_pseudoinversa():
    A = np.array([[1.0, 0], [1, 1]])
    A_plus = np.linalg.pinv(A)
    assert np.allclose(A_plus, [[1, 0], [-1, 1]])
    assert np.allclose(A_plus @ [1, 0], [1, -1])   # Exemplul 1
    assert np.allclose(A_plus @ [1, 1], [1, 0])    # Exemplul 2


def test_exemplul_3_solutia_de_norma_minima():
    A = np.array([[1.0, 1, 0], [0, 1, 1]])
    x = np.linalg.pinv(A) @ [2, 4]
    assert np.allclose(x, [0, 2, 2])
    assert np.isclose(np.linalg.norm(x), np.sqrt(8))


def test_conditiile_penrose():
    A = np.array([[1.0, 2, 3], [2, 4, 6]])  # rang 1
    P = np.linalg.pinv(A)
    assert np.allclose(A @ P @ A, A)
    assert np.allclose(P @ A @ P, P)
    assert np.allclose((A @ P).T, A @ P)
    assert np.allclose((P @ A).T, P @ A)


def test_exemplul_pca_din_curs():
    X = np.array([[1.0, 2], [2, 3], [3, 5], [4, 6]])
    mu, V1, evr = pca(X, 1)
    assert np.allclose(mu, [2.5, 4.0])
    assert np.allclose(np.abs(V1[:, 0]), [0.576, 0.817], atol=1e-3)
    assert np.isclose(evr[0], 0.9956, atol=1e-4)


def test_eckart_young():
    A = np.random.default_rng(0).standard_normal((8, 6))
    s = np.linalg.svd(A, compute_uv=False)
    for k in range(1, 6):
        assert np.isclose(np.linalg.norm(A - aproximare_rang_k(A, k)), np.sqrt(np.sum(s[k:] ** 2)))


def test_robust_pca_separa_rang_mic_de_rar():
    rng = np.random.default_rng(1)
    L0 = rng.standard_normal((60, 2)) @ rng.standard_normal((2, 60))
    S0 = np.zeros((60, 60))
    S0[rng.random((60, 60)) < 0.05] = 5
    L, S = robust_pca(L0 + S0)
    assert np.linalg.norm(L - L0) / np.linalg.norm(L0) < 1e-3


def test_pseudoinversa_separa_cand_M_are_rang_complet():
    m_I, m_T = np.array([0.45, 0.40, 0.70, 0.15]), np.array([0.50, 0.35, 0.10, 1.80])
    pixel = 0.3 * m_I + 0.6 * m_T
    a = separa_cu_pseudoinversa(pixel[None, :], [m_I, m_T])
    assert np.allclose(a, [[0.3, 0.6]])
