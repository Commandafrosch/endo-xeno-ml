# Endo-Xeno SMILES Classification Pipeline

Machine Learning Pipeline zur Klassifikation von endogenen und xenobiotischen Molekuelen basierend auf SMILES-Repraesentationen.

## Projektstruktur

```
├── config/
│   └── config.yaml          # Konfigurationsdatei
├── data/raw/
│   ├── endo-smiles_v2.smi   # Endogene Molekuele (COCONUT, HMDB)
│   └── xeno-smiles_v2.smi   # Xenobiotische Molekuele (CECscreen)
├── doc/
│   └── main.pdf             # Dokumentation
├── slurm/
│   ├── run_full_pipeline.sh # Haupt-Pipeline-Script
│   └── step0X_*.sh          # Einzelne Pipeline-Schritte
├── src/
│   └── *.py                 # Python-Module
└── environment.yml          # Conda-Umgebung
```

## Installation

```bash
conda env create -f environment.yml
conda activate endo-xeno-ml
```

## Ausfuehrung

### Lokal

```bash
cd src
python step01_preprocessing.py --input-dir ../data/raw --output-dir ../results
python step02_fingerprint_analysis.py --input-file ../results/processed/molecules_with_descriptors.csv
python step03_train.py
python run_visualization.py
python step06_generate_doc_variables.py
```

### SLURM-Cluster

```bash
cd slurm
./run_full_pipeline.sh
```

## Pipeline-Schritte

1. **Preprocessing**: SMILES-Standardisierung, Deskriptorberechnung
2. **Fingerprints**: Morgan Fingerprint Generierung (Radius=2, 2048 Bit)
3. **Training**: Random Forest Klassifikator mit Scaffold-Split
4. **Visualisierung**: Plots fuer Dokumentation
5. **Doc-Variablen**: LaTeX-Makros aus Ergebnissen

## Ausgaben

- `results/processed/molecules_with_descriptors.csv`
- `results/fingerprints/morgan_fingerprints.npz`
- `results/models/random_forest_model.pkl`
- `results/models/evaluation_results.json`
- `results/plots/` (diverse Visualisierungen)
- `doc/variables/doc_variables.tex`

## Anforderungen

- Python 3.9
- RDKit
- scikit-learn
- pandas, numpy, scipy
- matplotlib, seaborn

Siehe `environment.yml` fuer vollstaendige Abhaengigkeiten.








