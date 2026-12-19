# SVD pentru separarea imaginilor de inflamație prostatică vs. cancer de prostată

Proiect de matematică: folosim **descompunerea în valori singulare (SVD)** pentru a reprezenta compact
patch-uri de imagine (ROI) și pentru a separa două clase: *inflamație (prostatită)* și *cancer*.
Teoria (cu demonstrații) este în [`docs/raport.pdf`](docs/raport.pdf).

> **Atenție:** datele din experiment sunt **simulate** (`src/synthetic.py`). Proiectul este educațional,
> **nu** este un instrument de diagnostic și rezultatele nu au valoare clinică. În practică, prostata se
> investighează prin RMN (nu radiografie), iar diagnosticul final este histopatologic.

## Metode
1. Centrare + SVD a matricei de date `X = U Σ Vᵀ` (rânduri = imagini vectorizate).
2. **Subspații SVD pe clasă** – clasificare prin reziduul minim `‖z − V_k V_kᵀ z‖` (≡ verosimilitate maximă generalizată).
3. **SVD + LDA** și un **centroid pe pixeli** ca baze de comparație.
4. Alegerea lui `k` prin validare încrucișată; evaluare pe set de test separat; test de robustețe la zgomot.

## Rulare
```bash
pip install -r requirements.txt
python -m pytest -q                 # verifică numeric teoremele (SVD, Eckart–Young, Weyl, PCA)
python -m src.experiments           # generează results/*.png și results/metrics.json
cd docs && python make_tables.py && xelatex raport.tex && xelatex raport.tex   # reconstruiește PDF-ul
```

## Date reale (opțional)
Puneți patch-uri PNG (tonuri de gri, decupate din ROI, **anonimizate**) în:
```
data/real/inflamatie/*.png
data/real/cancer/*.png
```
și rulați `python -m src.experiments --real data/real`. Respectați licența setului
(ex. PROSTATEx/TCIA) și faceți împărțirea train/test **pe pacient**, nu pe imagine.

## Structură
```
src/synthetic.py   generator de date simulate      src/svd_tools.py  SVD, trunchiere, proiecții
src/classify.py    clasificatori                   src/experiments.py  experimentul complet
tests/             verificări numerice             docs/              raport LaTeX + PDF
results/           figuri și metrici
```
