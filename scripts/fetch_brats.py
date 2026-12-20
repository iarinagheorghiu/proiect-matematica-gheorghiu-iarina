"""Construieste setul minim de date reale: aceeasi felie axiala din mai multe cazuri BraTS 2021.

Sursa: oglinda publica Hugging Face rocky93/BraTS_segmentation (fara autentificare).
Volumele BraTS sunt coregistrate la atlasul SRI24 (240 x 240 x 155, 1 mm izotrop), deci
aceeasi cota z arata aproximativ aceeasi anatomie la toti pacientii: fondul unei colectii
de felii are rang redus, ca in eigenfaces.

Se descarca intai doar segmentarile (~60 KB fiecare) pentru primele `candidates` cazuri,
se alege cota z* la care cele mai multe cazuri au tumora captanta, apoi se descarca cele
patru secvente doar pentru cele `keep` cazuri cu cea mai mare arie captanta la z*. Feliile
se subesantioneaza de 2 ori (120 x 120) si se salveaza in data/brats_cohort.npz.

Utilizare:
    uv run --extra fetch python scripts/fetch_brats.py --cache DIR [--candidates 40] [--keep 16]

Etichete BraTS: 1 = nucleu necrotic, 2 = edem peritumoral, 4 = tumora captanta.
"""

import argparse
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

BASE = "https://huggingface.co/datasets/rocky93/BraTS_segmentation/resolve/main"
SEQUENCES = ("t1", "t1ce", "t2", "flair")


def download(case, kind, cache):
    path = cache / f"{case}_{kind}.nii.gz"
    if not path.exists():
        urllib.request.urlretrieve(f"{BASE}/{case}/{case}_{kind}.nii.gz", path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True, help="director pentru fisierele NIfTI descarcate")
    ap.add_argument("--candidates", type=int, default=40)
    ap.add_argument("--keep", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "brats_cohort.npz")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    cases = [f"BraTS2021_{i:05d}" for i in range(args.candidates)]
    et_area = {}
    for case in cases:
        try:
            seg = np.asarray(nib.load(download(case, "seg", args.cache)).dataobj)
        except Exception as exc:  # unele numere de caz lipsesc din oglinda
            print(f"{case}: sarit ({exc.__class__.__name__})")
            continue
        et_area[case] = (seg == 4).sum(axis=(0, 1))
    counts = sum((a > 100).astype(int) for a in et_area.values())
    z = int(counts.argmax())
    print(f"z* = {z}: {counts[z]} cazuri cu tumora captanta > 100 voxeli")

    X_all, seg_all, chosen = [], [], []
    for case in sorted(et_area, key=lambda c: -et_area[c][z]):
        if len(chosen) == args.keep:
            break
        try:
            vols = [np.asarray(nib.load(download(case, s, args.cache)).dataobj, dtype=np.float32) for s in SEQUENCES]
        except Exception as exc:  # caz incomplet in oglinda
            print(f"{case}: sarit, secventa lipsa ({exc.__class__.__name__})")
            continue
        seg = np.asarray(nib.load(download(case, "seg", args.cache)).dataobj)
        chosen.append(case)
        # Subesantionare 2x: media blocurilor 2x2 pentru intensitati, un voxel din 2x2 pentru etichete.
        X_all.append(np.stack([v[:, :, z].reshape(120, 2, 120, 2).mean(axis=(1, 3)) for v in vols], axis=-1))
        seg_all.append(seg[::2, ::2, z].astype(np.uint8))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.stack(X_all, axis=-1).astype(np.float32), seg=np.stack(seg_all, axis=-1),
                        cases=np.array(chosen), z=z, sequences=np.array([s.upper() for s in SEQUENCES]))
    print(f"salvat {args.out}: cazuri {chosen}, X {np.stack(X_all, axis=-1).shape}")


if __name__ == "__main__":
    main()
