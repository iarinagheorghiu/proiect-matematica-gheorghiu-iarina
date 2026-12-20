"""Imagini RMN simulate (fantoma), pentru care stim exact componentele.

Modelul este cel din problema propusa, pe fiecare secventa RMN:
    A = B + I + T + E
    B = tesutul cerebral normal (fondul)
    I = radionecroza (inflamatie dupa radioterapie)
    T = recidiva tumorala
    E = zgomot

Fiecare pacient are 4 secvente: T1c, FLAIR, ADC, rCBV. Fiecare tesut are o
"semnatura" = cat de luminos apare pe fiecare secventa. Valorile sunt alese doar
ca sa respecte ce se stie din literatura:
  - pe T1c si FLAIR radionecroza si recidiva arata aproape la fel (de aici problema);
  - radionecroza are ADC mare si perfuzie (rCBV) mica;
  - recidiva are ADC mic si perfuzie (rCBV) mare.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

SECVENTE = ["T1c", "FLAIR", "ADC", "rCBV"]
TESUT = np.array([0.55, 0.50, 0.80, 1.20])         # creier normal
LCR = np.array([0.15, 0.08, 3.00, 0.10])           # lichidul din ventricule
SEMNATURA_I = np.array([0.45, 0.40, 0.70, 0.15])   # radionecroza
SEMNATURA_T = np.array([0.50, 0.35, 0.10, 1.80])   # recidiva

DIM = 64  # imaginile au 64 x 64 pixeli


def _grila():
    y, x = np.mgrid[-1:1:DIM * 1j, -1:1:DIM * 1j]
    return x, y


def harta_fond():
    """Creierul (o elipsa) si cele doua ventricule (elipse mici)."""
    x, y = _grila()
    creier = (x / 0.8) ** 2 + (y / 0.95) ** 2 < 1
    ventricule = (((x + 0.12) / 0.07) ** 2 + (y / 0.25) ** 2 < 1) | (((x - 0.12) / 0.07) ** 2 + (y / 0.25) ** 2 < 1)
    tesut = gaussian_filter((creier & ~ventricule) * 1.0, 1)
    lcr = gaussian_filter(ventricule * 1.0, 1)
    return tesut, lcr, creier


def harti_leziune(tip, cx, cy):
    """Radionecroza = inel; recidiva = disc plin; mixt = inel + un nodul mic."""
    x, y = _grila()
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    inel = gaussian_filter(((r > 0.08) & (r < 0.18)) * 1.0, 1)
    disc = gaussian_filter((r < 0.15) * 1.0, 1)
    nodul = gaussian_filter((np.sqrt((x - cx - 0.13) ** 2 + (y - cy) ** 2) < 0.07) * 1.0, 1)
    zero = np.zeros((DIM, DIM))
    if tip == "radionecroza":
        return inel, zero
    if tip == "recidiva":
        return zero, disc
    return inel, nodul  # mixt


def pacient(tip, cx, cy, zgomot=0.03, rng=None):
    """Intoarce un dictionar cu imaginea A (64 x 64 x 4) si componentele ei."""
    rng = rng if rng is not None else np.random.default_rng(0)
    tesut, lcr, creier = harta_fond()
    a_I, a_T = harti_leziune(tip, cx, cy)
    B = tesut[..., None] * TESUT + lcr[..., None] * LCR
    I = a_I[..., None] * SEMNATURA_I
    T = a_T[..., None] * SEMNATURA_T
    E = zgomot * rng.standard_normal(B.shape)
    return {"A": B + I + T + E, "B": B, "I": I, "T": T, "E": E,
            "harta_I": a_I, "harta_T": a_T, "creier": creier, "tip": tip}


def cohorta(n=21, seed=0):
    """n pacienti, cu leziunea in locuri diferite; tipurile se repeta pe rand."""
    rng = np.random.default_rng(seed)
    tipuri = ["radionecroza", "recidiva", "mixt"]
    lista = []
    for j in range(n):
        unghi = rng.uniform(0, 2 * np.pi)
        raza = rng.uniform(0.35, 0.5)
        lista.append(pacient(tipuri[j % 3], 0.8 * raza * np.cos(unghi), 0.95 * raza * np.sin(unghi), rng=rng))
    return lista
