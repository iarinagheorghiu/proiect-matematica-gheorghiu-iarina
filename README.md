# Separarea radionecrozei de recidiva glioblastomului în RMN multiparametric

Temă de cercetare pentru Cursul 9 (Algebră liniară pentru IA): problema propusă pentru
prostată (PI-RADS 4) transpusă la glioblastomul tratat. Modelul este `A = B + I + C + E`
(fond, radionecroză/inflamație, recidivă, zgomot), atacat pe cele patru direcții din curs:
SVD, Robust PCA, HOSVD și NMF, plus demixare prin pseudoinversa Moore–Penrose.

- `report/main.pdf`: partea teoretică, cu demonstrații, rezultate și discuție (sursa: `report/main.tex`)
- `src/gbm_separare/`: implementarea
- `tests/`: verificarea numerică a fiecărui rezultat teoretic din raport
- `data/brats_cohort.npz`: setul minim real (16 felii BraTS 2021 la aceeași cotă, sub 1 MB)
- `scripts/fetch_brats.py`: reconstruiește setul real din oglinda publică Hugging Face
- `scripts/run_experiments.py`: rulează toate experimentele, scrie figurile și cifrele pentru LaTeX

## Rulare

```bash
uv sync
uv run pytest
uv run python scripts/run_experiments.py      # ~1 minut
uv run --extra fetch python scripts/fetch_brats.py --cache /tmp/brats   # opțional
tectonic report/main.tex                       # compilează PDF-ul
```

Datele BraTS provin din BraTS 2021 (Baid et al., 2021; Menze et al., 2015; Bakas et al., 2017),
prin oglinda `rocky93/BraTS_segmentation`. Citează aceste lucrări dacă folosești datele.
