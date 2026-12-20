"""Verifica numeric rezultatele teoretice demonstrate in raport."""

import numpy as np
import pytest

from gbm_separare.algebra import pinv, soft_threshold, svt, truncated_svd
from gbm_separare.metrics import auc, separability
from gbm_separare.nmf import nmf
from gbm_separare.phantom import make_phantom
from gbm_separare.pipeline import pinv_unmix, svd_mode_partition
from gbm_separare.rpca import rpca_ialm
from gbm_separare.tensor import fold, hosvd, mode_product, tucker_to_tensor, unfold

rng = np.random.default_rng(42)


def test_pinv_satisfies_penrose_conditions():
    A = rng.standard_normal((7, 4)) @ rng.standard_normal((4, 9))  # rang 4
    P = pinv(A)
    assert np.allclose(A @ P @ A, A)
    assert np.allclose(P @ A @ P, P)
    assert np.allclose((A @ P).T, A @ P)
    assert np.allclose((P @ A).T, P @ A)


def test_pinv_gives_minimum_norm_least_squares():
    A = rng.standard_normal((6, 3)) @ rng.standard_normal((3, 8))
    b = rng.standard_normal(6)
    x = pinv(A) @ b
    x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(x, x_ref)
    z = (np.eye(8) - pinv(A) @ A) @ rng.standard_normal(8)  # z in Ker(A)
    assert np.linalg.norm(A @ (x + z) - b) == pytest.approx(np.linalg.norm(A @ x - b))
    assert np.linalg.norm(x + z) > np.linalg.norm(x)


def test_eckart_young_error_and_optimality():
    A = rng.standard_normal((30, 20))
    s = np.linalg.svd(A, compute_uv=False)
    k = 5
    err = np.linalg.norm(A - truncated_svd(A, k))
    assert err == pytest.approx(np.sqrt((s[k:] ** 2).sum()))
    assert np.linalg.norm(A - truncated_svd(A, k), 2) == pytest.approx(s[k])
    for _ in range(50):  # nicio matrice aleatoare de rang k nu face mai bine
        B = rng.standard_normal((30, k)) @ rng.standard_normal((k, 20))
        assert np.linalg.norm(A - B) >= err


def _objective_l1(X, Y, tau):
    return 0.5 * np.linalg.norm(X - Y) ** 2 + tau * np.abs(X).sum()


def _objective_nuc(X, Y, tau):
    return (
        0.5 * np.linalg.norm(X - Y) ** 2
        + tau * np.linalg.svd(X, compute_uv=False).sum()
    )


def test_soft_threshold_is_prox_of_l1():
    Y, tau = rng.standard_normal((8, 8)), 0.4
    X = soft_threshold(Y, tau)
    for _ in range(200):
        Z = X + 0.1 * rng.standard_normal(X.shape)
        assert _objective_l1(X, Y, tau) <= _objective_l1(Z, Y, tau) + 1e-12


def test_svt_is_prox_of_nuclear_norm():
    Y, tau = rng.standard_normal((8, 6)), 0.8
    X, _ = svt(Y, tau)
    for _ in range(200):
        Z = X + 0.1 * rng.standard_normal(X.shape)
        assert _objective_nuc(X, Y, tau) <= _objective_nuc(Z, Y, tau) + 1e-12


def test_rpca_recovers_low_rank_plus_sparse():
    n, r = 100, 3
    L0 = rng.standard_normal((n, r)) @ rng.standard_normal((r, n)) / np.sqrt(n)
    S0 = np.zeros((n, n))
    idx = rng.random((n, n)) < 0.05
    S0[idx] = rng.choice([-1.0, 1.0], idx.sum())
    L, S, info = rpca_ialm(L0 + S0)
    assert np.linalg.norm(L - L0) / np.linalg.norm(L0) < 1e-4
    assert np.linalg.norm(S - S0) / np.linalg.norm(S0) < 1e-4
    assert info["rank"] == r


def test_unfold_fold_and_mode_product():
    X = rng.standard_normal((4, 5, 3))
    for n in range(3):
        assert np.allclose(fold(unfold(X, n), n, X.shape), X)
    M = rng.standard_normal((2, 5))
    Y = mode_product(X, M, 1)
    assert np.allclose(Y, np.einsum("ijk,lj->ilk", X, M))


def test_hosvd_exact_all_orthogonal_and_error_bound():
    X = rng.standard_normal((10, 9, 4))
    G, U, spectra = hosvd(X)
    assert np.allclose(tucker_to_tensor(G, U), X)
    for n in range(3):  # toate-ortogonalitatea nucleului
        Gn = unfold(G, n)
        gram = Gn @ Gn.T
        assert np.allclose(gram, np.diag(np.diag(gram)), atol=1e-10)
        assert np.allclose(np.sqrt(np.diag(gram)), spectra[n])
    ranks = (4, 3, 2)
    Gt, Ut, _ = hosvd(X, ranks)
    err2 = np.linalg.norm(X - tucker_to_tensor(Gt, Ut)) ** 2
    bound = sum((spectra[n][r:] ** 2).sum() for n, r in enumerate(ranks))
    assert err2 <= bound + 1e-10


def test_nmf_objective_is_non_increasing():
    V = rng.random((40, 4)) @ rng.random((4, 6))
    W, H, history = nmf(V, 3, n_iter=300, n_restarts=1)
    assert (W >= 0).all() and (H >= 0).all()
    assert np.all(np.diff(history) <= 1e-9 * history[0])


def test_svd_separates_components_with_orthogonal_supports():
    # Propozitia: suporturi disjuncte pe linii si coloane => SVD separa exact.
    I = np.zeros((20, 20))
    I[:8, :8] = rng.random((8, 8))
    C = np.zeros((20, 20))
    C[12:, 12:] = 3 + rng.random((8, 8))
    est, _, purity, _ = svd_mode_partition(I + C, {"I": I, "C": C})
    assert np.allclose(est["I"], I) and np.allclose(est["C"], C)
    assert np.allclose(purity[purity > 0], 1)


def test_single_channel_is_not_identifiable():
    # P = 1: matricea semnaturilor 1x2 are rang 1, deci sigma_min = 0.
    assert separability([np.array([0.45]), np.array([0.50])]) == pytest.approx(
        0, abs=1e-12
    )
    ph = make_phantom("mixt")
    sig = [ph["signatures"]["I"], ph["signatures"]["C"]]
    assert separability(sig) > 0.5
    a = pinv_unmix(ph["I"] + ph["C"], sig)  # fara zgomot: recuperare exacta
    assert np.allclose(a[0], ph["a_I"]) and np.allclose(a[1], ph["a_C"])


def test_auc():
    assert auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0


def test_stable_pcp_beats_noise_on_low_rank_plus_sparse():
    n, r, sigma = 100, 3, 0.01
    L0 = rng.standard_normal((n, r)) @ rng.standard_normal((r, n)) / np.sqrt(n)
    S0 = np.zeros((n, n))
    idx = rng.random((n, n)) < 0.05
    S0[idx] = rng.choice([-1.0, 1.0], idx.sum())
    A = L0 + S0 + sigma * rng.standard_normal((n, n))
    from gbm_separare.rpca import stable_pcp

    L, S, info = stable_pcp(A, sigma)
    assert info["rank"] == r
    assert np.linalg.norm(L - L0) / np.linalg.norm(L0) < 0.1
