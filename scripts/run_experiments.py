"""Ruleaza toate experimentele din raport si scrie figurile si cifrele folosite de LaTeX.

Iesiri:
    report/figures/*.pdf          figurile
    report/generated/rezultate.tex macro-uri \\newcommand cu fiecare cifra citata in text
    report/generated/rezultate.json aceleasi cifre, pentru inspectie

Utilizare:  uv run python scripts/run_experiments.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation

from gbm_separare.metrics import auc, cosine, rayleigh_sigma, rel_error, separability
from gbm_separare.phantom import SEQUENCES, make_cohort, make_disjoint_slice, make_phantom
from gbm_separare.pipeline import label_by_perfusion, nmf_unmix, pinv_unmix, svd_mode_partition
from gbm_separare.algebra import truncated_svd
from gbm_separare.rpca import rpca_ialm, stable_pcp
from gbm_separare.tensor import hosvd, tucker_to_tensor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
GEN = ROOT / "report" / "generated"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "figure.dpi": 150, "savefig.bbox": "tight"})

R = {}  # nume macro -> valoare


def tex_num(text):
    """Virgula zecimala, ca in textele academice romanesti."""
    return text.replace(".", "{,}")


def put(name, value, fmt="{:.3f}"):
    R[name] = fmt.format(value) if isinstance(value, float) else str(value)


def show(ax, img, title, cmap="gray", vmin=None, vmax=None):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")


# ----------------------------------------------------------------------------------
# Experimentul 1: o singura sectiune, SVD si partitionarea modurilor (directia 1)
# ----------------------------------------------------------------------------------

def exp_single_slice():
    for tag, ph in (("Mixt", make_phantom("mixt")), ("Disj", make_disjoint_slice())):
        p = 0  # T1c, secventa la care ambele leziuni capteaza
        parts = {c: ph[c][..., p] for c in ("B", "I", "C", "E")}
        est, labels, purity, s = svd_mode_partition(ph["A"][..., p], parts)
        put(f"svdErrI{tag}", rel_error(est["I"], parts["I"]))
        put(f"svdErrC{tag}", rel_error(est["C"], parts["C"]))
        put(f"svdNmodesI{tag}", labels.count("I"))
        put(f"svdNmodesC{tag}", labels.count("C"))
        # Puritatea medie ponderata cu energia, pe primele 20 de moduri.
        w = s[:20] ** 2
        put(f"svdPurity{tag}", float((purity[:20] * w).sum() / w.sum()))
        # Aceeasi partitionare dupa eliminarea fondului (oracol): ramane doar ipoteza I vs C.
        lesion_parts = {c: parts[c] for c in ("I", "C", "E")}
        est2, _, _, _ = svd_mode_partition(ph["A"][..., p] - parts["B"], lesion_parts)
        put(f"svdBgErrI{tag}", rel_error(est2["I"], parts["I"]))
        put(f"svdBgErrC{tag}", rel_error(est2["C"], parts["C"]))
        if tag == "Mixt":
            ph_mixt, s_mixt, labels_mixt = ph, s, labels
        # Obstructia PCP: lambda ||S0||_1 vs ||S0||_* pentru leziunea adevarata.
        S0 = parts["I"] + parts["C"]
        lam = 1 / np.sqrt(max(S0.shape))
        put(f"pcpRatio{tag}", float(lam * np.abs(S0).sum() / np.linalg.svd(S0, compute_uv=False).sum()))
        L, S, info = rpca_ialm(ph["A"][..., p])
        les = (ph["a_I"] + ph["a_C"]) > 0.1
        put(f"pcpSliceRank{tag}", info["rank"])
        put(f"pcpSliceAUC{tag}", auc(np.abs(S)[ph["brain"]], les[ph["brain"]]))
        put(f"pcpSliceLesionInS{tag}", float(np.abs(S[les]).sum() / np.abs(S0[les]).sum()))

    # Figura: secventele fantomei si spectrele.
    ph = ph_mixt
    fig, axes = plt.subplots(2, 4, figsize=(7, 3.6))
    for p, name in enumerate(SEQUENCES):
        show(axes[0, p], ph["A"][..., p], f"A: {name}")
    show(axes[1, 0], ph["B"][..., 0], "B (fond), T1c")
    show(axes[1, 1], ph["a_I"], "I: radionecroza", cmap="magma", vmin=0, vmax=1)
    show(axes[1, 2], ph["a_C"], "C: recidiva", cmap="magma", vmin=0, vmax=1)
    ax = axes[1, 3]
    for c, style in (("B", "-"), ("I", "--"), ("C", ":")):
        sv = np.linalg.svd(ph[c][..., 0], compute_uv=False)
        ax.semilogy(np.arange(1, 41), sv[:40] / sv[0], style, label=c)
    ax.semilogy(np.arange(1, 41), s_mixt[:40] / s_mixt[0], "k-", lw=0.6, label="A")
    ax.set_ylim(1e-4, 1.5)
    ax.set_title(r"$\sigma_k/\sigma_1$ (T1c)")
    ax.set_xlabel("k")
    ax.legend(frameon=False, fontsize=6)
    ax.set_box_aspect(1)
    fig.savefig(FIG / "fantoma.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------
# Cohorta sintetica: tensorul de ordin 4 si matricea D = X_(x,y,p ; pacient)
# ----------------------------------------------------------------------------------

def normalize_cohort(co):
    A = co["A"]
    scale = np.array([np.percentile(A[:, :, p, :][co["brain"]], 99) for p in range(A.shape[2])])
    sc = scale[None, None, :, None]
    out = {k: co[k] / sc for k in ("A", "B", "I", "C", "E")}
    out["scale"] = scale
    return out


def to_matrix(X):
    return X.reshape(-1, X.shape[-1])


def exp_cohort():
    co = make_cohort(30)
    nz = normalize_cohort(co)
    X, B, I, C = nz["A"], nz["B"], nz["I"], nz["C"]
    m, n, P, N = X.shape
    D = to_matrix(X)
    brain4 = np.broadcast_to(co["brain"][:, :, None, None], X.shape)
    les = (co["a_I"] + co["a_C"]) > 0.1          # (m, n, N)
    brain3 = np.broadcast_to(co["brain"][:, :, None], les.shape)
    put("cohortN", N)
    put("cohortSize", m)
    sigma = rayleigh_sigma(X[~brain4])
    put("sigmaHat", sigma)
    put("noiseFloorB", rel_error(B + nz["E"], B))

    def score(L, S, tag, rank):
        L, S = L.reshape(X.shape), S.reshape(X.shape)
        put(f"errB{tag}", rel_error(L[brain4], B[brain4]))
        put(f"auc{tag}", auc(np.linalg.norm(S, axis=2)[brain3], les[brain3]))
        put(f"rank{tag}", rank)
        return S

    for k, word in ((1, "i"), (3, "iii"), (5, "v")):  # numele macro-urilor LaTeX nu pot contine cifre
        Lk = truncated_svd(D, k)
        score(Lk, D - Lk, f"PCA{word}", k)
    L, S, info = rpca_ialm(D)
    score(L, S, "PCP", info["rank"])
    L, S, info = stable_pcp(D, sigma)
    S_spcp = score(L, S, "SPCP", info["rank"])

    # Directia 3: HOSVD (r, r, P, k) vs PCA de rang k, pe 10 realizari ale zgomotului.
    errs = {"pca": [], "hosvd": []}
    for seed in range(10):
        # Aceeasi anatomie si aceleasi leziuni, zgomot nou: refacem doar observatia.
        rng = np.random.default_rng(100 + seed)
        clean = (co["B"] + co["I"] + co["C"])
        sig = 0.03 * clean.reshape(-1, P, N).max(axis=0)[None, None]
        A = np.abs(clean + sig * (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)))
        Xs = A / nz["scale"][None, None, :, None]
        errs["pca"].append(rel_error(truncated_svd(to_matrix(Xs), 3).reshape(X.shape)[brain4], B[brain4]))
        G, U, _ = hosvd(Xs, (40, 40, P, 3))
        errs["hosvd"].append(rel_error(tucker_to_tensor(G, U)[brain4], B[brain4]))
    for k, v in errs.items():
        put(f"stab{k}Mean", float(np.mean(v)))
        put(f"stab{k}Std", float(np.std(v)), "{:.4f}")
    put("paramsPCA", m * n * P * 3 + 3 * N + 3, "{:d}")
    put("paramsHOSVD", 40 * 40 * P * 3 + 2 * m * 40 + P * P + N * 3, "{:d}")
    return co, nz, S_spcp


# ----------------------------------------------------------------------------------
# Directia 4: demixare in spatiul secventelor (NMF nesupervizat, pseudoinversa)
# ----------------------------------------------------------------------------------

def exp_unmixing(co, nz, S):
    m, n, P, N = S.shape
    S_vox = np.moveaxis(S, 3, 2)                 # (m, n, N, P): fiecare voxel e un vector din R^P
    brain3 = np.broadcast_to(co["brain"][:, :, None], (m, n, N))
    I_true, C_true = np.moveaxis(nz["I"], 3, 2), np.moveaxis(nz["C"], 3, 2)
    a_I, a_C = co["a_I"], co["a_C"]
    roi = binary_dilation((a_I + a_C) > 0.05, iterations=2, structure=np.ones((3, 3, 1)))
    inside = (a_I + a_C) > 0.2
    label_C = (a_C > a_I)[inside]
    sig_true = [co["signatures"]["I"] / nz["scale"], co["signatures"]["C"] / nz["scale"]]

    maps, H, history = nmf_unmix(S_vox, brain3, k=2)
    iI, iC = label_by_perfusion(H)
    put("nmfCosI", cosine(H[iI], sig_true[0]))
    put("nmfCosC", cosine(H[iC], sig_true[1]))
    put("nmfIters", len(history))
    for tag, (aI, aC, mI, mC) in {
        "NMF": (maps[iI], maps[iC], H[iI], H[iC]),
        "Pinv": (*pinv_unmix(S_vox, sig_true), *sig_true),
    }.items():
        Ih, Ch = aI[..., None] * mI, aC[..., None] * mC
        put(f"errI{tag}", rel_error(Ih[roi], I_true[roi]))
        put(f"errC{tag}", rel_error(Ch[roi], C_true[roi]))
        eI = np.linalg.norm(Ih, axis=-1)
        eC = np.linalg.norm(Ch, axis=-1)
        frac = np.clip(eC, 0, None) / (np.clip(eI, 0, None) + np.clip(eC, 0, None) + 1e-9)
        put(f"aucIC{tag}", auc(frac[inside], label_C))
        # Diagnostic pe pacient: fractia de energie atribuita recidivei.
        f_hat = np.array([(np.clip(eC[..., j], 0, None) ** 2).sum() / ((eI[..., j] ** 2).sum() + (eC[..., j] ** 2).sum()) for j in range(N)])
        f_true = np.array([(np.linalg.norm(C_true[:, :, j], axis=-1) ** 2).sum() / ((np.linalg.norm(I_true[:, :, j], axis=-1) ** 2).sum() + (np.linalg.norm(C_true[:, :, j], axis=-1) ** 2).sum()) for j in range(N)])
        put(f"corrF{tag}", float(np.corrcoef(f_hat, f_true)[0, 1]))
        pure = np.array([k != "mixt" for k in co["kinds"]])
        pred = f_hat[pure] > 0.5
        truth = np.array([k == "recidiva" for k in co["kinds"]])[pure]
        put(f"acc{tag}", f"{int((pred == truth).sum())}/{truth.size}")
        put(f"nPure", int(pure.sum()), "{:d}")
        if tag == "NMF":
            nmf_out = (aI, aC, f_hat, f_true)

    # Fuziunea secventelor: separabilitatea si AUC-ul I/C pentru subseturi de secvente.
    subsets = {"T1c": [0], "T1c+FLAIR": [0, 1], "T1c+FLAIR+ADC": [0, 1, 2], "T1c+FLAIR+rCBV": [0, 1, 3], "toate": [0, 1, 2, 3]}
    rows = []
    for name, idx in subsets.items():
        sig = [s_[idx] for s_ in sig_true]
        a = pinv_unmix(S_vox[..., idx], sig)
        frac = np.clip(a[1], 0, None) * np.linalg.norm(sig[1])
        frac = frac / (np.clip(a[0], 0, None) * np.linalg.norm(sig[0]) + frac + 1e-9)
        rows.append((name, separability(sig), auc(frac[inside], label_C)))
    with open(GEN / "tabel_secvente.tex", "w") as f:
        for name, sep, a in rows:
            f.write(f"{name} & {len(subsets[name])} & {tex_num(f'{sep:.3f}')} & {tex_num(f'{a:.3f}')} \\\\\n")
    R["_subsets"] = rows

    # Figura: trei pacienti (radionecroza, recidiva, mixt).
    aI, aC, f_hat, f_true = nmf_out
    picks = [co["kinds"].index(k) for k in ("radionecroza", "recidiva", "mixt")]
    vI, vC = np.percentile(aI, 99.9), np.percentile(aC, 99.9)  # aceeasi scala pentru toti pacientii
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.6))
    for r, j in enumerate(picks):
        show(axes[r, 0], nz["A"][:, :, 0, j], f"T1c, pacient {j} ({co['kinds'][j]})")
        show(axes[r, 1], co["a_I"][..., j], "I adevarat", "magma", 0, 1)
        show(axes[r, 2], aI[..., j], "I estimat (NMF)", "magma", 0, vI)
        show(axes[r, 3], co["a_C"][..., j], "C adevarat", "magma", 0, 1)
        show(axes[r, 4], aC[..., j], "C estimat (NMF)", "magma", 0, vC)
    fig.savefig(FIG / "cohorta_nmf.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3, 2.6))
    for kind, mk in (("radionecroza", "o"), ("recidiva", "s"), ("mixt", "^")):
        sel = np.array([k == kind for k in co["kinds"]])
        ax.scatter(f_true[sel], f_hat[sel], marker=mk, s=14, label=kind)
    ax.plot([0, 1], [0, 1], "k:", lw=0.7)
    ax.set_xlabel(r"$f_C$ adevarat")
    ax.set_ylabel(r"$\hat f_C$ (NMF)")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(FIG / "diagnostic.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------
# Date reale: cohorta BraTS 2021 la aceeasi cota axiala
# ----------------------------------------------------------------------------------

def exp_brats():
    d = np.load(ROOT / "data" / "brats_cohort.npz")
    X = d["X"].astype(float)
    seg = d["seg"]
    m, n, P, N = X.shape
    brain = X[:, :, 0, :] > 0                         # (m, n, N)
    for j in range(N):
        for p in range(P):
            X[:, :, p, j] /= np.percentile(X[:, :, p, j][brain[..., j]], 99)
    put("bratsN", N, "{:d}")
    put("bratsZ", int(d["z"]), "{:d}")
    L, S, info = rpca_ialm(to_matrix(X))
    S = S.reshape(X.shape)
    put("bratsRank", info["rank"], "{:d}")
    ET, ED, WT = seg == 4, seg == 2, seg > 0
    put("bratsAucWT", auc(np.linalg.norm(S, axis=2)[brain], WT[brain]))
    put("bratsAucWTflair", auc(X[:, :, 3, :][brain], WT[brain]))

    S_vox = np.moveaxis(S, 3, 2)
    maps, H, _ = nmf_unmix(S_vox, brain, k=2)
    # Criteriu: componenta cu ponderea T1ce relativa la FLAIR mai mare = tumora captanta (C).
    iC = int(np.argmax(H[:, 1] / (H[:, 3] + 1e-9)))
    iI = 1 - iC
    with open(GEN / "semnaturi_brats.tex", "w") as f:
        for name, i in (("$\\hat h_I$ (edem)", iI), ("$\\hat h_C$ (captantă)", iC)):
            f.write(name + " & " + " & ".join(tex_num(f"{v:.2f}") for v in H[i]) + " \\\\\n")
    tumor = (ET | ED) & brain
    frac = maps[iC] / (maps[iI] + maps[iC] + 1e-9)
    put("bratsAucETvsED", auc(frac[tumor], ET[tumor]))
    put("bratsAucETvsEDtce", auc(X[:, :, 1, :][tumor], ET[tumor]))
    put("bratsAucETvsEDratio", auc((X[:, :, 1, :] / (X[:, :, 3, :] + 1e-3))[tumor], ET[tumor]))
    put("bratsAucEDI", auc(maps[iI][brain], ED[brain]))
    put("bratsAucETC", auc(maps[iC][brain], ET[brain]))

    picks = np.argsort([-(ET[..., j]).sum() for j in range(N)])[:3]
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.6))
    for r, j in enumerate(picks):
        show(axes[r, 0], X[:, :, 1, j].T, f"T1ce, {d['cases'][j][-5:]}")
        show(axes[r, 1], X[:, :, 3, j].T, "FLAIR")
        show(axes[r, 2], seg[..., j].T, "etichete (ED, NCR, ET)", "magma", 0, 4)
        show(axes[r, 3], maps[iI][..., j].T, "I (NMF)", "magma", 0, np.percentile(maps[iI], 99.9))
        show(axes[r, 4], maps[iC][..., j].T, "C (NMF)", "magma", 0, np.percentile(maps[iC], 99.9))
    fig.savefig(FIG / "brats.pdf")
    plt.close(fig)


def main():
    exp_single_slice()
    co, nz, S = exp_cohort()
    exp_unmixing(co, nz, S)
    exp_brats()
    rows = R.pop("_subsets")
    with open(GEN / "rezultate.tex", "w") as f:
        f.write("% Generat de scripts/run_experiments.py; nu edita manual.\n")
        for k, v in sorted(R.items()):
            f.write(f"\\newcommand{{\\r{k}}}{{{tex_num(v)}}}\n")
    (GEN / "rezultate.json").write_text(json.dumps(R | {"subsets": rows}, indent=2))
    for k, v in sorted(R.items()):
        print(f"{k:24s} {v}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
