"""Descarca setul minim de date reale: 16 felii FLAIR din BraTS 2021.

Sursa: copia publica de pe Hugging Face "rocky93/BraTS_segmentation" (nu cere cont).
Toate volumele BraTS sunt aliniate la acelasi atlas, deci felia axiala 72 arata
aproximativ aceeasi zona a creierului la fiecare pacient (ca pozele de fete din
Eigenfaces, care sunt centrate la fel).

Rulare:  uv run --extra descarcare python descarca_brats.py
Rezultat: date/brats_flair.npz (imaginile 120 x 120 si segmentarea tumorii)
"""

import tempfile
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

ADRESA = "https://huggingface.co/datasets/rocky93/BraTS_segmentation/resolve/main"
PACIENTI = ["00000", "00002", "00003", "00006", "00016", "00018", "00019", "00020",
            "00021", "00022", "00025", "00028", "00030", "00032", "00033", "00036"]
FELIE = 72


def citeste(pacient, tip, folder):
    nume = f"BraTS2021_{pacient}"
    fisier = Path(folder) / f"{nume}_{tip}.nii.gz"
    if not fisier.exists():
        urllib.request.urlretrieve(f"{ADRESA}/{nume}/{nume}_{tip}.nii.gz", fisier)
    volum = np.asarray(nib.load(fisier).dataobj, dtype=np.float32)
    return volum[:, :, FELIE]


def main():
    flair, seg = [], []
    with tempfile.TemporaryDirectory() as folder:
        for p in PACIENTI:
            print("descarc pacientul", p)
            f = citeste(p, "flair", folder)
            s = citeste(p, "seg", folder)
            # micsoram imaginea de 2 ori (240 x 240 -> 120 x 120): media fiecarui bloc 2 x 2
            flair.append(f.reshape(120, 2, 120, 2).mean(axis=(1, 3)))
            seg.append(s[::2, ::2])
    Path("date").mkdir(exist_ok=True)
    np.savez_compressed("date/brats_flair.npz", flair=np.array(flair), seg=np.array(seg, dtype=np.uint8),
                        pacienti=np.array(PACIENTI))
    print("salvat date/brats_flair.npz")


if __name__ == "__main__":
    main()
