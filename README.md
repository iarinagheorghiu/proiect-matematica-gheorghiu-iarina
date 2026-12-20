# Separarea radionecrozei de recidiva glioblastomului

Temă de cercetare pentru Cursul 9 (Algebră liniară pentru IA). Problema din curs (prostata,
PI-RADS 4) este aplicată la glioblastom: după radioterapie, o leziune nouă poate fi
radionecroză (inflamație) sau recidivă a tumorii. Modelul este `A = B + I + T + E`.

- `raport/main.pdf`: raportul (sursa este `raport/main.tex`)
- `main.py`: rulează toate experimentele și salvează figurile în `raport/figuri/`
- `metode.py`: PCA, aproximarea de rang k, Robust PCA, separarea cu pseudoinversa
- `fantoma.py`: imaginile RMN simulate
- `descarca_brats.py`: descarcă cele 16 imagini reale BraTS 2021 în `date/brats_flair.npz`
- `test_curs.py`: verifică metodele pe exemplele numerice din curs

## Rulare

```bash
python -m venv .venv
source .venv/bin/activate        # pe Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                   # experimentele și figurile
python -m pytest                 # testele
python descarca_brats.py         # doar dacă vrei să descarci din nou datele
```
