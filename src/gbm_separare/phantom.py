"""Fantome sintetice de glioblastom tratat, cu componente cunoscute exact.

Modelul este cel aditiv din problema propusa, pentru fiecare secventa p:

    A_p = B_p + I_p + C_p + E_p

B este tesutul cerebral de fond (substanta alba, cenusie, LCR), I este procesul
inflamator/radionecroza indusa de tratament, C este recidiva tumorala, E este
zgomotul de achizitie. Fiecare componenta este produsul dintre o harta spatiala
de abundenta si o semnatura in spatiul secventelor (T1c, FLAIR, ADC, rCBV):

    X(x, y, p) = sum_t a_t(x, y) m_t(p) + E(x, y, p)

Valorile semnaturilor sunt ilustrative si reproduc doar tiparul calitativ din
literatura: ambele leziuni capteaza contrast si sunt hiperintense FLAIR;
radionecroza are ADC crescut si perfuzie (rCBV) scazuta, recidiva are ADC scazut
si rCBV crescut.

make_phantom construieste o singura felie (folosita pentru analiza SVD a unei
sectiuni, ca in problema propusa); make_cohort construieste o colectie de pacienti
cu anatomie usor variabila si leziuni in pozitii diferite (tensorul de ordin 4).
"""

import numpy as np
from scipy.ndimage import gaussian_filter

SEQUENCES = ("T1c", "FLAIR", "ADC", "rCBV")

# Semnaturile tesutului de fond (unitati arbitrare; ADC in 1e-3 mm^2/s, rCBV relativ la SA).
BACKGROUND = {
    "SC": np.array([0.50, 0.55, 0.85, 1.80]),   # substanta cenusie
    "SA": np.array([0.60, 0.45, 0.75, 1.00]),   # substanta alba
    "LCR": np.array([0.15, 0.08, 3.00, 0.10]),  # lichid cefalorahidian
}
# Contributiile aditive (excesul de semnal fata de fond) ale celor doua leziuni.
LESION = {
    "I": np.array([0.45, 0.40, 0.70, 0.15]),  # radionecroza: capteaza, ADC mare, rCBV mic
    "C": np.array([0.50, 0.35, 0.10, 1.80]),  # recidiva: capteaza, ADC mic, rCBV mare
}

LESION_TYPES = ("radionecroza", "recidiva", "mixt")


def _grid(size):
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    return x, y


def _background_maps(size, scale=1.0, shift=(0.0, 0.0)):
    x, y = _grid(size)
    x, y = (x - shift[0]) / scale, (y - shift[1]) / scale
    r = np.sqrt((x / 0.80) ** 2 + (y / 0.95) ** 2)
    brain = r < 1
    gm = brain & (r > 0.80)
    vent = (((x + 0.12) / 0.07) ** 2 + (y / 0.25) ** 2 < 1) | (((x - 0.12) / 0.07) ** 2 + (y / 0.25) ** 2 < 1)
    wm = brain & ~gm & ~vent
    s = 1.2 * size / 128
    maps = {"SC": gaussian_filter(gm * 1.0, s), "SA": gaussian_filter(wm * 1.0, s), "LCR": gaussian_filter(vent * 1.0, s)}
    return maps, brain


def _lesion_maps(kind, size, center, rng):
    """Radionecroza: inel neregulat ("bule de sapun"); recidiva: nodul compact."""
    x, y = _grid(size)
    zero = np.zeros((size, size))
    cx, cy = center
    rr = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    texture = gaussian_filter(rng.standard_normal((size, size)), 3 * size / 128)
    texture = (texture - texture.min()) / (texture.max() - texture.min())
    ring = ((rr > 0.07) & (rr < 0.19)) * (texture > 0.35)
    rn = np.clip(gaussian_filter(ring.astype(float), 1.5 * size / 128) * 1.3, 0, 1)
    nod = ((x - cx - 0.11) / 0.08) ** 2 + ((y - cy - 0.04) / 0.07) ** 2 < 1
    tr = np.clip(gaussian_filter(nod.astype(float), 1.5 * size / 128), 0, 1)
    if kind == "radionecroza":
        return rn, zero
    if kind == "recidiva":
        solid = np.clip(gaussian_filter((rr < 0.15) * 1.0, 1.5 * size / 128), 0, 1)
        return zero, np.maximum(tr, solid)
    if kind == "mixt":
        return rn, tr
    raise ValueError(f"tip de leziune necunoscut: {kind}")


def _observe(clean, noise, rng):
    """Zgomot Rician, ca in imaginile de magnitudine RMN; sigma relativ la maximul fiecarei secvente."""
    sigma = noise * clean.reshape(-1, clean.shape[-1]).max(axis=0)
    z = rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
    return np.abs(clean + sigma * z)


def _compose(maps, a_i, a_c, gain=1.0):
    B = gain * sum(maps[t][..., None] * BACKGROUND[t] for t in BACKGROUND)
    return B, a_i[..., None] * LESION["I"], a_c[..., None] * LESION["C"]


def make_phantom(kind="mixt", size=128, noise=0.03, seed=0, center=(0.30, -0.15)):
    """O felie: tensorul observat A (size, size, 4) si componentele B, I, C, E."""
    rng = np.random.default_rng(seed)
    maps, brain = _background_maps(size)
    a_i, a_c = _lesion_maps(kind, size, center, np.random.default_rng(1234))
    B, I, C = _compose(maps, a_i, a_c)
    A = _observe(B + I + C, noise, rng)
    return {"A": A, "B": B, "I": I, "C": C, "E": A - (B + I + C), "a_I": a_i, "a_C": a_c,
            "brain": brain, "kind": kind, "signatures": dict(LESION), "sequences": SEQUENCES}


def make_disjoint_slice(size=128, noise=0.03, seed=0):
    """Felie cu cele doua leziuni pe linii si coloane disjuncte (ipoteza Propozitiei SVD)."""
    rng = np.random.default_rng(seed)
    maps, brain = _background_maps(size)
    a_i, _ = _lesion_maps("radionecroza", size, (-0.35, -0.45), np.random.default_rng(1234))
    _, a_c = _lesion_maps("recidiva", size, (0.30, 0.45), np.random.default_rng(1234))
    B, I, C = _compose(maps, a_i, a_c)
    A = _observe(B + I + C, noise, rng)
    return {"A": A, "B": B, "I": I, "C": C, "E": A - (B + I + C), "a_I": a_i, "a_C": a_c,
            "brain": brain, "kind": "disjunct", "signatures": dict(LESION), "sequences": SEQUENCES}


def make_cohort(n_patients=30, size=96, noise=0.03, seed=0):
    """Colectie de pacienti: tensorul de ordin 4 X(x, y, p, pacient) si componentele lui.

    Fiecare pacient are anatomia sablonului usor scalata/translatata si cu un castig
    de intensitate, iar leziunea (radionecroza, recidiva sau mixta) e plasata aleator
    in substanta alba.
    """
    rng = np.random.default_rng(seed)
    shape = (size, size, len(SEQUENCES), n_patients)
    A, B, I, C = (np.zeros(shape) for _ in range(4))
    a_I, a_C = np.zeros((size, size, n_patients)), np.zeros((size, size, n_patients))
    brain = np.zeros((size, size), bool)
    kinds = []
    for j in range(n_patients):
        scale = rng.uniform(0.95, 1.05)
        shift = rng.uniform(-0.03, 0.03, 2)
        maps, br = _background_maps(size, scale, shift)
        brain |= br
        angle = rng.uniform(0, 2 * np.pi)
        radius = rng.uniform(0.35, 0.55)
        center = (radius * np.cos(angle) * 0.8, radius * np.sin(angle) * 0.95)
        kind = LESION_TYPES[j % 3]
        kinds.append(kind)
        a_I[..., j], a_C[..., j] = _lesion_maps(kind, size, center, rng)
        B[..., j], I[..., j], C[..., j] = _compose(maps, a_I[..., j], a_C[..., j], gain=rng.uniform(0.95, 1.05))
        A[..., j] = _observe(B[..., j] + I[..., j] + C[..., j], noise, rng)
    return {"A": A, "B": B, "I": I, "C": C, "E": A - (B + I + C), "a_I": a_I, "a_C": a_C,
            "brain": brain, "kinds": kinds, "signatures": dict(LESION), "sequences": SEQUENCES}
