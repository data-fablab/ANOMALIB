# Detection d'anomalies dans des pieces industrielles

Projet Data Science — DataScientest / Mines Paris PSL (RNCP 7 Machine Learning Engineer)

Detection et classification d'anomalies visuelles sur pieces industrielles par deep learning non-supervise et supervise, evalue sur MVTec AD et RAD.

## Resultats cles

- **PatchCore** (baseline) : 0.982 image_AUROC moyen sur 15 categories MVTec AD
- **PatchCore + DINOv2** : +6.4% sur les categories difficiles (toothbrush 0.917 → 0.981)
- **Classification multi-classes** : ResNet-50 transfer learning atteint 0.95 macro F1 sur screw (5 types)
- **Robustesse RAD** : degradation moderee de -2.7% en conditions reelles (eclairage, angles, flou)

## Structure du projet

```
├── data/
│   ├── raw/                    MVTec AD (15 categories, ~5 Go)
│   └── rad/                    RAD dataset (4 categories)
│
├── notebooks/
│   ├── 1.0-adrien-data-exploration.ipynb
│   ├── 1.1-adrien-mask-analysis.ipynb
│   ├── 2.0-adrien-preprocessing.ipynb
│   ├── 3.0-adrien-patchcore-baseline.ipynb
│   ├── 3.1-adrien-model-comparison.ipynb
│   ├── 3.2-adrien-interpretability.ipynb
│   ├── 4.0-adrien-ensemble.ipynb
│   ├── 4.1-adrien-hard-cases-analysis.ipynb
│   ├── 5.0-adrien-defect-classification.ipynb
│   └── 5.1-adrien-rad-evaluation.ipynb
│
├── src/
│   ├── features/
│   │   └── build_features.py       MVTecDataset + DefectClassificationDataset
│   ├── models/
│   │   ├── train_model.py          Entrainement anomaly detection (anomalib)
│   │   ├── train_model_3d.py       Entrainement sur MVTec 3D-AD
│   │   ├── classifier.py           SimpleCNN + ResNet50Transfer (from scratch)
│   │   ├── train_classifier.py     Entrainement classification multi-classes
│   │   └── eval_rad.py             Evaluation PatchCore sur RAD
│   └── streamlit/
│       └── app.py                  Application de demonstration
│
├── models/                         Checkpoints et resultats CSV
├── reports/
│   ├── rapport_modelisation.md     Rapport complet (10 sections)
│   └── figures/                    Figures generees par les notebooks
│
└── pyproject.toml
```

## Approche

### Phase 1 — Detection d'anomalies (non-supervise)

4 modeles compares via anomalib sur MVTec AD :

| Modele | Type | image_AUROC |
|---|---|---|
| **PatchCore** | Memory bank (k-NN) | **0.982** |
| PaDiM | Gaussienne multivariee | 0.955 |
| EfficientAD | Teacher-Student + AE | 0.952 |
| STFPM | Teacher-Student | 0.852 |

Tests statistiques : Friedman (p=0.049), Wilcoxon PatchCore vs PaDiM (p=0.007).

### Phase 2 — Amelioration des cas difficiles

| Strategie | Cible | Gain |
|---|---|---|
| PatchCore + DINOv2 @518 | toothbrush, pill | +6.4%, +4.3% |
| PatchCore WRN-50 @384/512 | screw, capsule | +1.3%, +0.3% |
| DRAEM (augmentation synthetique) | toothbrush | +3.6% |
| Ensemble DINOv2 + EfficientAD | moyenne | +1.8% |

### Phase 3 — Classification multi-classes (supervise, from scratch)

CNN code en PyTorch pour classifier le type de defaut sur les images anomales :

| Modele | cable (8) | pill (7) | screw (5) | metal_nut (4) | hazelnut (4) |
|---|---|---|---|---|---|
| SimpleCNN | 0.27 | 0.19 | 0.14 | 0.79 | 0.80 |
| **ResNet-50 TL** | **0.61** | **0.62** | **0.95** | **0.94** | **0.93** |

### Phase 4 — Evaluation de robustesse (RAD)

PatchCore evalue sur RAD (conditions reelles) : degradation moderee (-2.7% image_AUROC).

## Installation

```bash
uv sync                    # Dependances de base
uv sync --extra app        # + Streamlit (pour la demo)
```

### Donnees

- **MVTec AD** : telecharger depuis https://www.mvtec.com/company/research/datasets/mvtec-ad et placer dans `data/raw/`
- **RAD** : telecharger depuis https://github.com/hustCYQ/RAD-dataset (Google Drive) et placer dans `data/rad/`

## Usage

```bash
# Anomaly detection (anomalib)
python src/models/train_model.py --model patchcore
python src/models/train_model.py --model patchcore_vit --categories toothbrush pill

# Classification multi-classes (from scratch)
python src/models/train_classifier.py --model resnet50 --categories cable pill screw

# Evaluation RAD
python src/models/eval_rad.py --data-dir data/rad
```

## Auteur

Adrien Megret — DataScientest / Mines Paris PSL (2025-2026)

## References

- Bergmann et al. (2019). MVTec AD. CVPR.
- Roth et al. (2022). PatchCore — Towards Total Recall. CVPR.
- Oquab et al. (2023). DINOv2. arXiv:2304.07193.
- Chen et al. (2024). RAD. CASE 2024.
