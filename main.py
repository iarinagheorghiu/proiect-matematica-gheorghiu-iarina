"""Ruleaza toate experimentele din raport, afiseaza rezultatele si salveaza figurile.

Rulare:  uv run python main.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import NMF

import fantoma
from metode import aproximare_rang_k, pca, proiecteaza_si_reconstruieste, robust_pca, separa_cu_pseudoinversa

FIGURI = "raport/figuri/"
os.makedirs(FIGURI, exist_ok=True)
plt.rcParams.update({"font.size": 8})


def imagine(ax, img, titlu, cmap="gray", vmax=None):
    ax.imshow(img, cmap=cmap, vmin=0 if vmax else None, vmax=vmax)
    ax.set_title(titlu)
    ax.axis("off")


# =====================================================================
# Partea A: "Eigenbrains" pe date reale (BraTS), pasii din Eigenfaces
# =====================================================================
def partea_A():
    print("\n=== Partea A: Eigenbrains pe 16 felii FLAIR reale ===")
    d = np.load("date/brats_flair.npz")
    flair, seg = d["flair"], d["seg"]
    n = len(flair)
    # Normalizare: fiecare imagine impartita la intensitatea ei tipica (percentila 99 din creier)
    flair = np.array([f / np.percentile(f[f > 0], 99) for f in flair])

    # Pasul 1: matricea datelor, cate o imagine (vectorizata) pe fiecare linie
    X = flair.reshape(n, -1)
    print("matricea datelor X:", X.shape)

    # Pasii 2-4: media, centrarea, SVD, alegerea lui k
    mu, _, evr = pca(X, 1)
    k95 = int(np.searchsorted(np.cumsum(evr), 0.95)) + 1
    print("primele 3 rate ale variantei explicate:", np.round(evr[:3], 3))
    print("k pentru 95% din varianta:", k95)

    # Pasii 5-7 + detectia "non-fetelor" (9.9): pentru fiecare pacient invatam spatiul
    # din ceilalti 15, apoi reconstruim imaginea lui. Tumora nu seamana cu ceilalti,
    # deci nu se reconstruieste bine: apare in diferenta |x - x_hat|.
    rapoarte, rezultate = [], []
    for j in range(n):
        altii = np.delete(X, j, axis=0)
        mu_j, Vk, evr_j = pca(altii, n - 1)
        k = int(np.searchsorted(np.cumsum(evr_j), 0.95)) + 1
        x_hat = proiecteaza_si_reconstruieste(X[j], mu_j, Vk[:, :k])
        diferenta = np.abs(X[j] - x_hat).reshape(flair[j].shape)
        creier = flair[j] > 0
        tumora = seg[j] > 0
        if tumora.any():  # un pacient nu are tumora pe aceasta felie
            rapoarte.append(diferenta[tumora].mean() / diferenta[creier & ~tumora].mean())
        rezultate.append((x_hat.reshape(flair[j].shape), diferenta))
    print("eroarea de reconstructie in tumora / in creierul sanatos, pe %d pacienti cu tumora:" % len(rapoarte))
    print("  medie = %.2f, minim = %.2f, maxim = %.2f" % (np.mean(rapoarte), np.min(rapoarte), np.max(rapoarte)))

    fig, ax = plt.subplots(figsize=(3, 2.2))
    ax.plot(np.arange(1, n + 1), np.cumsum(evr), "o-", ms=3)
    ax.axhline(0.95, color="gray", ls=":")
    ax.set_xlabel("numarul de componente k")
    ax.set_ylabel("varianta explicata cumulata")
    fig.savefig(FIGURI + "A_varianta.pdf", bbox_inches="tight")

    fig, axes = plt.subplots(3, 5, figsize=(7.5, 4.6))
    imagine(axes[0, 0], mu.reshape(flair[0].shape).T, "creierul mediu $\\mu$")
    for i in range(1, 5):
        axes[0, i].axis("off")
    _, V4, _ = pca(X, 4)
    for i in range(4):
        imagine(axes[0, i + 1], V4[:, i].reshape(flair[0].shape).T, f"eigenbrain {i + 1}", "RdBu_r")
    for r, j in enumerate([0, 1]):
        x_hat, diferenta = rezultate[j]
        imagine(axes[r + 1, 0], flair[j].T, f"FLAIR, pacientul {j + 1}")
        imagine(axes[r + 1, 1], x_hat.T, "reconstructie $\\hat x$")
        imagine(axes[r + 1, 2], diferenta.T, "$|x - \\hat x|$", "magma")
        imagine(axes[r + 1, 3], seg[j].T > 0, "tumora (adevarul)", "magma")
        axes[r + 1, 4].axis("off")
    fig.savefig(FIGURI + "A_eigenbrains.pdf", bbox_inches="tight")
    plt.close("all")


# =====================================================================
# Partea B: tema de cercetare pe fantoma (stim adevarul)
# =====================================================================
def directia_1_svd():
    print("\n=== Directia 1: SVD pe o singura imagine (T1c, leziune mixta) ===")
    p = fantoma.pacient("mixt", 0.35, -0.2)
    A = p["A"][..., 0]
    s = np.linalg.svd(A, compute_uv=False)
    energie = np.cumsum(s ** 2) / np.sum(s ** 2)
    print("energia primului mod: %.3f; a primelor 3: %.3f" % (energie[0], energie[2]))
    leziune = p["I"][..., 0] + p["T"][..., 0]
    for k in (1, 3, 10):
        Ak = aproximare_rang_k(A, k)
        eroare = np.linalg.norm(A - Ak)
        print("k = %2d: ||A - A_k||_F = %.3f, sqrt(suma sigma_i^2 ramase) = %.3f" % (k, eroare, np.sqrt(np.sum(s[k:] ** 2))))

    fig, axes = plt.subplots(1, 6, figsize=(9, 1.8))
    imagine(axes[0], A, "A (T1c)")
    imagine(axes[1], leziune, "I + T (adevarul)", "magma")
    for i, k in enumerate((1, 3, 10)):
        imagine(axes[2 + i], aproximare_rang_k(A, k), f"$A_{{{k}}}$")
    axes[5].semilogy(np.arange(1, 31), s[:30], "o-", ms=2)
    axes[5].set_title("$\\sigma_i$")
    fig.savefig(FIGURI + "B1_svd.pdf", bbox_inches="tight")
    plt.close("all")


def directia_2_robust_pca(pacienti):
    print("\n=== Directia 2: Robust PCA pe colectia de pacienti ===")
    n = len(pacienti)
    S_toate = np.zeros((fantoma.DIM, fantoma.DIM, 4, n))
    for sec in range(4):
        # Ca la Eigenfaces: fiecare pacient este o coloana a matricei D
        D = np.column_stack([p["A"][..., sec].ravel() for p in pacienti])
        L, S = robust_pca(D)
        S_toate[:, :, sec, :] = S.reshape(fantoma.DIM, fantoma.DIM, n)
        if sec == 0:
            print("D are dimensiunea", D.shape, "; rangul lui L =", np.linalg.matrix_rank(L, tol=1e-3 * np.linalg.norm(L, 2)))
    leziune = np.stack([np.linalg.norm(p["I"] + p["T"], axis=-1) > 0.1 for p in pacienti], axis=-1)
    energie_S = np.linalg.norm(S_toate, axis=2)
    print("|S| mediu in leziune: %.3f, in afara leziunii: %.3f" % (energie_S[leziune].mean(), energie_S[~leziune].mean()))

    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.4))
    for c, j in enumerate([0, 1, 2, 3]):
        imagine(axes[0, c], pacienti[j]["A"][..., 0], f"T1c, pacient {j + 1}")
        imagine(axes[1, c], np.abs(S_toate[:, :, 0, j]), "|S| (partea rara)", "magma")
    fig.savefig(FIGURI + "B2_rpca.pdf", bbox_inches="tight")
    plt.close("all")
    return S_toate


def fractie_recidiva(a_I, a_T, leziune):
    """Cat din leziune este atribuit recidivei (doar pixelii leziunii, doar valorile pozitive)."""
    i, t = np.clip(a_I[leziune], 0, None).sum(), np.clip(a_T[leziune], 0, None).sum()
    return t / (i + t)


def directia_3_pseudoinversa(pacienti, S_toate):
    print("\n=== Directia 3: secventele RMN impreuna, separare cu pseudoinversa ===")
    semnaturi = [fantoma.SEMNATURA_I, fantoma.SEMNATURA_T]
    M = np.column_stack(semnaturi)
    print("M (4 x 2) are rangul", np.linalg.matrix_rank(M))
    print("M doar pe T1c (1 x 2) are rangul", np.linalg.matrix_rank(M[:1]))

    rezultate = []
    for j, p in enumerate(pacienti):
        S = S_toate[:, :, :, j]
        leziune = np.linalg.norm(S, axis=-1) > 0.2   # pixelii unde Robust PCA a gasit ceva
        a4 = separa_cu_pseudoinversa(S, semnaturi)                         # toate cele 4 secvente
        a1 = separa_cu_pseudoinversa(S[..., :1], [m[:1] for m in semnaturi])  # doar T1c
        rezultate.append((p["tip"], fractie_recidiva(a4[..., 0], a4[..., 1], leziune),
                          fractie_recidiva(a1[..., 0], a1[..., 1], leziune), a4))

    print("pacient | tip          | fractie recidiva (4 secvente) | (doar T1c)")
    for j, (tip, f4, f1, _) in enumerate(rezultate):
        print("%7d | %-12s | %.2f                          | %.2f" % (j + 1, tip, f4, f1))
    corecte4 = sum((f4 > 0.5) == (tip == "recidiva") for tip, f4, _, _ in rezultate if tip != "mixt")
    corecte1 = sum((f1 > 0.5) == (tip == "recidiva") for tip, _, f1, _ in rezultate if tip != "mixt")
    pure = sum(tip != "mixt" for tip, *_ in rezultate)
    print("diagnostic corect la pacientii cu leziune pura: %d/%d cu 4 secvente, %d/%d doar cu T1c" % (corecte4, pure, corecte1, pure))

    fig, axes = plt.subplots(3, 5, figsize=(7.5, 4.6))
    for r, j in enumerate([0, 1, 2]):
        p, a4 = pacienti[j], rezultate[j][3]
        imagine(axes[r, 0], p["A"][..., 0], f"T1c ({p['tip']})")
        imagine(axes[r, 1], p["harta_I"], "RN adevarat", "magma", 1)
        imagine(axes[r, 2], np.clip(a4[..., 0], 0, None), "RN estimat", "magma", 1)
        imagine(axes[r, 3], p["harta_T"], "recidiva adevarat", "magma", 1)
        imagine(axes[r, 4], np.clip(a4[..., 1], 0, None), "recidiva estimat", "magma", 1)
    fig.savefig(FIGURI + "B3_pseudoinversa.pdf", bbox_inches="tight")
    plt.close("all")


def directia_4_nmf(pacienti, S_toate):
    print("\n=== Directia 4: NMF (factorizare nenegativa) ===")
    creier = pacienti[0]["creier"]
    # V: fiecare linie = un pixel din creier (al oricarui pacient), coloanele = cele 4 secvente
    V = np.concatenate([np.clip(S_toate[:, :, :, j][creier], 0, None) for j in range(len(pacienti))])
    model = NMF(n_components=2, init="nndsvda", max_iter=2000, random_state=0)
    W = model.fit_transform(V)
    H = model.components_
    H = H / np.linalg.norm(H, axis=1, keepdims=True)
    reale = [m / np.linalg.norm(m) for m in (fantoma.SEMNATURA_I, fantoma.SEMNATURA_T)]
    # Componenta cu perfuzia (rCBV) cea mai mare relativ la T1c este recidiva
    idx_T = int(np.argmax(H[:, 3] / H[:, 0]))
    idx_I = 1 - idx_T
    np.set_printoptions(precision=2, suppress=True)
    print("ordinea secventelor:", fantoma.SECVENTE)
    print("semnatura gasita pentru radionecroza:", H[idx_I], " reala:", reale[0])
    print("semnatura gasita pentru recidiva:    ", H[idx_T], " reala:", reale[1])
    print("cosinusul dintre semnatura gasita si cea reala: I %.3f, T %.3f"
          % (H[idx_I] @ reale[0], H[idx_T] @ reale[1]))


def main():
    partea_A()
    directia_1_svd()
    pacienti = fantoma.cohorta()
    S_toate = directia_2_robust_pca(pacienti)
    directia_3_pseudoinversa(pacienti, S_toate)
    directia_4_nmf(pacienti, S_toate)


if __name__ == "__main__":
    main()
