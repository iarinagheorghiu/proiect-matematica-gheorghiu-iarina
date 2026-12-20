"""Partitionarea modurilor singulare (directia 1) si demixarea in spatiul secventelor (directia 4).

Directiile 2 si 3 se aplica direct cu rpca.rpca_ialm / rpca.stable_pcp si tensor.hosvd.
"""

import numpy as np

from .algebra import pinv
from .nmf import nmf


def svd_mode_partition(A, truths):
    """Atribuire oracol a fiecarui mod singular componentei cu care e cel mai aliniat.

    truths: dictionar nume -> matrice adevarata (de ex. B, I, C, E), cu suma A.
    Coeficientul componentei G pe directia u_j v_j^T este u_j^T G v_j; deoarece
    componentele insumeaza A, coeficientii insumeaza sigma_j.
    Intoarce estimarile pe componente, eticheta si puritatea fiecarui mod, valorile singulare.
    """
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    names = list(truths)
    coef = np.array([[U[:, j] @ truths[c] @ Vt[j] for c in names] for j in range(s.size)])
    labels = [names[i] for i in np.argmax(coef, axis=1)]
    total = np.abs(coef).sum(axis=1)
    purity = np.divide(coef.max(axis=1), total, out=np.zeros_like(total), where=total > 0)
    est = {c: np.zeros_like(A) for c in names}
    for j, c in enumerate(labels):
        est[c] += s[j] * np.outer(U[:, j], Vt[j])
    return est, labels, purity, s


def nmf_unmix(S, mask, k=2, seed=0):
    """NMF pe partea pozitiva a componentei rare: voxelii pe linii, secventele pe coloane.

    S are ultima axa = secventele; mask selecteaza voxelii. Intoarce hartile de
    abundenta (k, *mask.shape), semnaturile H (k, P) si istoricul obiectivului.
    """
    V = np.maximum(S[mask], 0.0)
    W, H, history = nmf(V, k, seed=seed)
    maps = np.zeros((k, *mask.shape))
    for i in range(k):
        maps[i][mask] = W[:, i]
    return maps, H, history


def pinv_unmix(S, signatures):
    """Demixare liniara prin pseudoinversa: a(x) = M^+ s(x), M = [m_1 ... m_K] (P x K)."""
    M = np.column_stack(signatures)
    flat = S.reshape(-1, S.shape[-1])
    abund = flat @ pinv(M).T
    return abund.T.reshape(len(signatures), *S.shape[:-1])


def label_by_perfusion(H, p_t1c=0, p_rcbv=3):
    """Criteriu biologic: componenta cu raportul rCBV/T1c mai mare este recidiva.

    Intoarce (index I, index C) pentru k = 2 componente.
    """
    ratio = H[:, p_rcbv] / (H[:, p_t1c] + 1e-12)
    c = int(np.argmax(ratio))
    return 1 - c, c
