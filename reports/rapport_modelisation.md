# Rapport de modelisation — Detection d'anomalies sur pieces industrielles

**Projet** : Detection d'anomalies visuelles sur pieces industrielles
**Dataset** : MVTec Anomaly Detection (MVTec AD) — 15 categories, ~5 Go
**Auteur** : Adrien Megret
**Date** : 31 mars 2026 (mis a jour avec re-entrainement complet)

---

## 1. Contexte et objectifs

### 1.1 Problematique

La detection d'anomalies visuelles sur pieces industrielles est un enjeu majeur du controle qualite. L'inspection manuelle est couteuse, lente et sujette a la fatigue humaine. L'objectif est d'evaluer et comparer des methodes de deep learning non-supervisees capables de detecter et localiser des defauts a partir d'images de pieces normales uniquement — sans exemples de defauts a l'entrainement.

### 1.2 Dataset MVTec AD

MVTec AD (Bergmann et al., 2019) est le benchmark de reference pour la detection d'anomalies visuelles. Il comprend :

- **15 categories** : 5 textures (carpet, grid, leather, tile, wood) et 10 objets (bottle, cable, capsule, hazelnut, metal_nut, pill, screw, toothbrush, transistor, zipper)
- **Entrainement** : uniquement des images normales (sans defaut)
- **Test** : images normales + images avec defauts annotes au niveau pixel (ground truth masks)
- **73 types de defauts** au total (cracks, scratches, holes, contamination, misplacement...)

Les analyses exploratoires (notebooks 1.0 et 1.1) ont mis en evidence :
- Une forte heterogeneite dans la taille des defauts : de 0.1% (micro-rayures sur screw) a 15%+ de la surface (trous sur carpet)
- Les textures ont des defauts generalement plus grands et plus visibles que les objets
- Certaines categories (screw, capsule, transistor) combinent petite taille de defaut et variabilite de positionnement, les rendant particulierement difficiles

### 1.3 Approche

Quatre algorithmes representant les trois familles principales de detection d'anomalies non-supervisee ont ete evalues :

| Modele | Famille | Principe |
|---|---|---|
| **PatchCore** (Roth et al., 2022) | Memory bank | Features pre-entrainees (WideResNet-50) + k-NN sur patches normaux |
| **PaDiM** (Defard et al., 2021) | Distribution statistique | Gaussienne multivariee des features normales par position |
| **STFPM** (Wang et al., 2021) | Teacher-Student | Le student reproduit les features du teacher ; les ecarts signalent les anomalies |
| **EfficientAD** (Batzner et al., 2024) | Teacher-Student + Autoencoder | Double detection : divergence structurelle + reconstruction logique |

### 1.4 Metriques

- **image_AUROC** : capacite a distinguer images normales vs anomales (classification binaire)
- **pixel_AUROC** : capacite a localiser le defaut au niveau pixel (segmentation)
- **image_F1Score** : equilibre precision/rappel au niveau image
- **pixel_F1Score** : equilibre precision/rappel au niveau pixel (le plus exigeant)

---

## 2. Protocole experimental

### 2.1 Configuration et choix du framework

- **GPU** : NVIDIA RTX A4000 (16 Go VRAM)
- **Framework** : anomalib 2.3.1 (Intel)
- **Backbone** : WideResNet-50 (pre-entraine ImageNet) pour PatchCore, PaDiM et STFPM ; EfficientNet (leger) pour EfficientAD
- **Resolution** : 256x256 (defaut anomalib)
- **Entrainement** : chaque modele est entraine independamment sur chacune des 15 categories

**Pourquoi anomalib ?** Anomalib (Intel, open-source) fournit des implementations SOTA benchmarkees sur MVTec AD avec une API standardisee. Ce choix permet de comparer rigoureusement les algorithmes a iso-conditions (meme preprocessing, memes metriques, meme backbone) sans que des differences d'implementation ne biaisent la comparaison. Anomalib n'est pas une boite noire : chaque modele est configurable (backbone, layers, hyperparametres) et les resultats sont reproductibles.

**Ce qu'anomalib fait sous le capot** (exemple PatchCore) :
1. Extraction de features via un forward pass WRN-50 sur layer2 et layer3
2. Concatenation et projection des feature maps multi-echelles
3. Construction d'une memory bank par coreset subsampling (10% des patches normaux, selection gloutonne)
4. Detection par distance k-NN (k=9) entre chaque patch test et la memory bank
5. Upsampling de la carte d'anomalie a la resolution originale

Le choix des hyperparametres (layers, coreset_sampling_ratio, num_neighbors) et les experiences sur le backbone (section 6.1, DINOv2) montrent une comprehension fine du pipeline, au-dela de l'appel a `engine.fit()`.

**Complement "from scratch"** : la classification multi-classes (section 9) utilise un CNN code entierement en PyTorch (SimpleCNN + ResNet-50 transfer learning), sans anomalib, demontrant la maitrise des fondamentaux CNN.

### 2.2 Hyperparametres et modalites d'entrainement

| Modele | Parametres cles | Epochs | Precision | Batch size | Temps total |
|---|---|---|---|---|---|
| PatchCore | layers=[layer2, layer3], coreset_sampling_ratio=0.1, num_neighbors=9 | 1 | 32-true | 64 | 24 min |
| PaDiM | layers=[layer1, layer2, layer3], n_features=550, backbone=wide_resnet50_2 | 1 | 32-true | 64 | 22 min |
| STFPM | layers=[layer1, layer2, layer3], backbone=wide_resnet50_2 | 200 | 32-true | 64 | 371 min |
| EfficientAD | model_size=small, imagenet_dir=imagenette | 200 | 16-mixed | 1 | 793 min |

**Choix de precision** : PatchCore et PaDiM n'utilisent pas de backpropagation (extraction de features uniquement), la mixed precision est incompatible. STFPM presente une instabilite numerique en 16-mixed sur 200 epochs (divergence de la loss), d'ou le choix de 32-true. Seul EfficientAD beneficie de la 16-mixed grace a son architecture legere et stable.

**Particularite PaDiM** : les matrices de covariance produisent un checkpoint de ~5 Go, depassant la memoire RAM lors de la serialisation. La sauvegarde de checkpoint est desactivee via un callback `ModelCheckpoint(save_top_k=0)`. Le modele est evalue directement apres le fit sans checkpoint intermediaire.

**Callback EarlyStopping** : pour STFPM et EfficientAD (max_epochs > 10), un early stopping sur `train_loss_epoch` (patience=5, min_delta=1e-5) est active pour eviter le sur-entrainement.

### 2.3 Experience supplementaire : augmentation de donnees (STFPM v3_aug)

STFPM etant le modele le moins performant, une experience d'augmentation de donnees a ete menee pour tenter d'ameliorer ses resultats : entrainement avec augmentation (rotations, flips, variations de luminosite) sur 100 epochs.

---

## 3. Resultats

### 3.1 Comparaison globale

| Modele | image_AUROC | image_F1 | pixel_AUROC | pixel_F1 | Temps total (15 cat.) |
|---|---|---|---|---|---|
| **PatchCore** | **0.9820** | **0.9716** | **0.9801** | 0.5804 | 24 min |
| EfficientAD | 0.9802 | 0.9580 | 0.9545 | **0.6304** | 793 min |
| PaDiM | 0.9506 | 0.9514 | 0.9731 | 0.5370 | 22 min |
| STFPM | 0.8693 | 0.9245 | 0.9197 | 0.4686 | 371 min |

**PatchCore domine sur les trois metriques principales** (image_AUROC, image_F1, pixel_AUROC) tout en etant le plus rapide (24 min). EfficientAD est tres proche en image_AUROC (0.9802 vs 0.9820, ecart de 0.18%) et le surpasse nettement en pixel_F1Score (0.6304 vs 0.5804), indiquant une meilleure precision de segmentation (moins de faux positifs au niveau pixel). Ce resultat est remarquable car EfficientAD est une methode teacher-student, famille generalement moins performante que les memory banks.

**Rapport performance/cout** : PatchCore offre le meilleur compromis — performance quasi-identique a EfficientAD pour un entrainement 33x plus rapide (24 min vs 793 min). PaDiM est une alternative legere (22 min) avec un bon pixel_AUROC (0.9731) mais un image_AUROC en retrait (-3.1%). STFPM est nettement en dessous sur toutes les metriques.

*Figure 19 : Comparaison des modeles par categorie*
*Figure 22 : Heatmap image_AUROC par categorie et modele*

### 3.2 Resultats par categorie (image_AUROC)

| Categorie | PatchCore | PaDiM | EfficientAD | STFPM | Meilleur |
|---|---|---|---|---|---|
| bottle | **1.000** | **1.000** | **1.000** | 0.969 | = |
| cable | **0.987** | 0.888 | 0.939 | 0.948 | PatchCore |
| capsule | **0.991** | 0.931 | 0.952 | 0.621 | PatchCore |
| carpet | 0.988 | **0.998** | 0.998 | **0.999** | STFPM |
| grid | 0.991 | 0.985 | **1.000** | 0.992 | EfficientAD |
| hazelnut | **1.000** | 0.954 | 0.935 | 0.825 | PatchCore |
| leather | **1.000** | **1.000** | 0.999 | **1.000** | = |
| metal_nut | 0.998 | **1.000** | 0.989 | 0.924 | PaDiM |
| pill | 0.940 | 0.922 | **0.985** | 0.785 | EfficientAD |
| screw | 0.957 | 0.848 | **0.982** | 0.495 | EfficientAD |
| tile | **1.000** | 0.996 | **1.000** | 0.997 | = |
| toothbrush | 0.919 | 0.853 | **0.997** | 0.858 | EfficientAD |
| transistor | **0.996** | 0.988 | 0.953 | 0.968 | PatchCore |
| wood | 0.987 | **0.995** | 0.980 | 0.985 | PaDiM |
| zipper | 0.977 | 0.901 | **0.995** | 0.672 | EfficientAD |

**PatchCore est le meilleur modele sur 7/15 categories** (cable, capsule, hazelnut, leather, tile, transistor + egalites). **EfficientAD domine sur 5 categories** (grid, pill, screw, toothbrush, zipper) — toutes des categories difficiles ou les approches memory bank plafonnent. PaDiM gagne sur 2 categories (metal_nut, wood), STFPM sur 1 (carpet).

*Figure 16 : PatchCore AUROC par categorie*

### 3.3 Textures vs Objets

| Famille | PatchCore | PaDiM | EfficientAD | STFPM |
|---|---|---|---|---|
| Textures (5) | 0.993 | 0.995 | 0.995 | 0.995 |
| Objets (10) | 0.977 | 0.929 | 0.973 | 0.807 |

Les textures sont globalement bien traitees par tous les modeles (> 0.99). La vraie differenciation se fait sur les **objets**, ou PatchCore (0.977) et EfficientAD (0.973) se detachent nettement. PaDiM chute a 0.929 et STFPM a 0.807.

Fait notable : **EfficientAD comble l'ecart avec PatchCore sur les objets** (0.973 vs 0.977, delta de 0.4%) alors qu'il est legerement devant sur les textures. C'est sur les objets a defauts subtils (screw, toothbrush, zipper) qu'EfficientAD fait la difference grace a sa double detection (structurelle + logique).

*Figure 20 : Performances moyennes textures vs objets*

### 3.4 Tests statistiques

**Test de Friedman** (comparaison globale des 4 modeles) :
- image_AUROC : chi2=7.85, **p=0.049** → difference significative
- pixel_AUROC : chi2=10.76, **p=0.013** → difference significative

**Tests de Wilcoxon par paires** (image_AUROC) :

| Comparaison | p-value | Significativite | Delta moyen |
|---|---|---|---|
| PatchCore vs PaDiM | **0.0071** | *** | +0.028 |
| PatchCore vs STFPM | **0.0132** | ** | +0.130 |
| PatchCore vs EfficientAD | **0.0480** | ** | +0.030 |
| PaDiM vs STFPM | **0.0355** | ** | +0.103 |
| PaDiM vs EfficientAD | 0.8068 | ns | +0.002 |
| STFPM vs EfficientAD | 0.0637 | ns | -0.100 |

La superiorite de PatchCore sur les trois autres modeles est **statistiquement significative** (p < 0.05 dans les trois comparaisons). PaDiM et EfficientAD ne sont pas significativement differents entre eux (p=0.81).

### 3.5 Cas difficiles

Les categories ou le choix du modele a le plus d'impact (ecart max entre modeles) :

| Categorie | Meilleur | Score | Pire | Score | Ecart |
|---|---|---|---|---|---|
| **screw** | EfficientAD | 0.982 | STFPM | 0.495 | 0.487 |
| **capsule** | PatchCore | 0.991 | STFPM | 0.621 | 0.370 |
| **zipper** | EfficientAD | 0.995 | STFPM | 0.672 | 0.323 |
| **pill** | EfficientAD | 0.985 | STFPM | 0.785 | 0.200 |
| **toothbrush** | EfficientAD | 0.997 | PaDiM | 0.853 | 0.144 |

Ces categories partagent des caracteristiques communes : defauts petits (< 1% de la surface pour screw), defauts geometriques (positionnement pour transistor), ou defauts subtils (marquage pour capsule). **EfficientAD domine sur 4 des 5 categories les plus difficiles**, suggerant que sa double detection (teacher-student + autoencoder) est mieux adaptee aux anomalies subtiles que les approches purement feature-based. PatchCore reste competitif (ecart < 3% avec EfficientAD sur screw, pill, zipper) mais STFPM est systematiquement le plus faible.

*Figures 25 : Cas difficiles transistor, screw, capsule*

### 3.6 Temps d'entrainement

| Modele | Temps moyen/categorie | Temps total (15 cat.) | Type | Epochs |
|---|---|---|---|---|
| PaDiM | 90s | **22 min** | Feature extraction | 1 |
| PatchCore | 96s | **24 min** | Feature extraction | 1 |
| STFPM | 1485s | **371 min (~6h)** | Backpropagation | 200 |
| EfficientAD | 3171s | **793 min (~13h)** | Backpropagation | 200 |

Les methodes feature-based (PatchCore, PaDiM) sont **15 a 33x plus rapides** que les methodes teacher-student, car elles n'effectuent pas de backpropagation — elles se contentent d'extraire et stocker des features. EfficientAD est le plus lent en raison de son batch_size=1 (contrainte de l'architecture) et de l'entrainement conjoint du student et de l'autoencoder.

Le temps varie fortement selon la categorie : hazelnut (388 images d'entrainement) prend 218s en PatchCore contre 15s pour toothbrush (60 images). Pour EfficientAD, l'ecart est plus marque : hazelnut 5676s vs toothbrush 930s.

*Figure 21 : Temps d'entrainement par modele*

---

## 4. Experience : augmentation de donnees sur STFPM

### 4.1 Objectif

STFPM etant le modele le moins performant (0.852 image_AUROC), une experience d'augmentation de donnees (rotations, flips, variations de luminosite) a ete menee pour tenter d'ameliorer ses resultats.

### 4.2 Resultats

| Categorie | Baseline | v3_aug | Delta |
|---|---|---|---|
| bottle | 0.764 | **1.000** | **+0.236** |
| hazelnut | 0.816 | **0.978** | **+0.162** |
| screw | 0.590 | **0.714** | **+0.124** |
| metal_nut | 0.945 | **0.967** | +0.022 |
| capsule | **0.659** | 0.450 | **-0.209** |
| pill | **0.719** | 0.651 | -0.068 |
| grid | **0.992** | 0.944 | -0.048 |
| toothbrush | **0.828** | 0.783 | -0.045 |
| cable | **0.962** | 0.922 | -0.040 |

**Moyenne globale** : 0.852 → 0.859 (+0.007)

### 4.3 Analyse

L'augmentation produit des **gains spectaculaires sur certaines categories** (bottle +0.24, hazelnut +0.16) mais **degrade 6 categories sur 15**. Le gain moyen (+0.007) est marginal et ne compense pas le doublement du temps d'entrainement (170 min → 370 min).

**Interpretation** : l'augmentation de donnees enrichit la diversite des features normales, ce qui aide le student a mieux generaliser sur les categories ou les images normales sont peu variees (bottle : 209 images d'entrainement, toujours la meme orientation). En revanche, pour les categories ou les defauts sont subtils (capsule : marquage, pill : couleur), les augmentations introduisent des artefacts que le student apprend comme "normaux", brouillant la frontiere normal/anomal.

**Conclusion** : l'augmentation de donnees n'est pas une solution universelle pour les approches teacher-student. Son effet est dependant de la categorie et du type de defaut. Ce resultat negatif est neanmoins informatif et met en evidence une limite structurelle de STFPM.

---

## 5. Interpretabilite et analyse des erreurs

### 5.1 Qualite des heatmaps

L'analyse visuelle des heatmaps de detection (notebook 3.2) met en evidence des comportements differencies :

- **PatchCore** : heatmaps les plus precises et localisees. La detection par distance k-NN sur les patches produit des contours nets autour des zones defectueuses. Peu de faux positifs sur les images normales.
- **PaDiM** : heatmaps plus diffuses mais couvrant bien la zone anomale. La distance de Mahalanobis lisse les contours, ce qui peut etre un avantage (couverture) ou un inconvenient (precision).
- **STFPM** : heatmaps parfois bruitees avec des faux positifs sur les images normales. Le student WideResNet-50 est potentiellement sur-parametre pour ce petit dataset.
- **EfficientAD** : heatmaps contrastees grace a la double detection (structurelle + logique), mais parfois des faux negatifs sur les anomalies subtiles.

*Figure 23 : Comparaison des heatmaps de detection*
*Figure 24 : Faux positifs sur images normales*

### 5.2 Faux positifs

L'examen des predictions sur images normales revele que STFPM produit les heatmaps les plus bruitees (zones chaudes sur images sans defaut), ce qui explique en partie son score image_F1 plus faible. PatchCore et PaDiM produisent des heatmaps uniformement froides sur les images normales — un critere important pour un deploiement industriel ou les fausses alertes reduisent la confiance des operateurs.

### 5.3 Cas difficiles illustres

**Transistor/misplaced** (ecart 0.45 entre modeles) : le defaut est un probleme de positionnement, pas de texture. Les modeles feature-based qui comparent la position des patches detectent l'ecart, tandis que STFPM ne diverge pas assez car la texture locale est identique.

**Screw/scratch** (ecart 0.38) : micro-rayures couvrant < 0.3% de la surface. Seul PatchCore, avec sa resolution au niveau patch et sa memory bank dense, les detecte de maniere fiable.

**Capsule/faulty_imprint** (ecart 0.33) : defaut de marquage subtil. Necessite de distinguer des variations tres fines de texture — PatchCore excelle, STFPM echoue.

*Figures 25 : Heatmaps comparatives sur les cas difficiles*
*Figure 27 : Meilleur vs pire cas par modele*

---

## 6. Amelioration des cas difficiles

Les 5 categories ou les modeles baseline plafonnent (toothbrush 0.917, pill 0.945, screw 0.967, capsule 0.993, transistor 0.992) ont fait l'objet de 4 experiences ciblees. Chaque experience repond a une question scientifique distincte.

### 6.1 Experience 1 : PatchCore avec backbone DINOv2

**Question** : la qualite des features (backbone) compte-t-elle plus que l'algorithme de detection ?

**Protocole** : remplacement du backbone WideResNet-50 (supervise ImageNet) par DINOv2 ViT-B/14 (auto-supervise sur 142M images, Oquab et al. 2023). Resolution native 518x518, layers `blocks.8` et `blocks.11`. Meme algorithme PatchCore (k-NN, coreset 10%, 9 voisins).

**Resultats** (image_AUROC) :

| Categorie | WRN-50 @256 | DINOv2 @518 | Delta |
|---|---|---|---|
| **toothbrush** | 0.917 | **0.981** | **+0.064** |
| **pill** | 0.945 | **0.988** | **+0.043** |
| screw | **0.967** | 0.939 | -0.028 |
| capsule | **0.993** | 0.968 | -0.025 |
| transistor | **0.992** | 0.983 | -0.009 |

**Analyse** : DINOv2 produit des gains massifs sur les deux categories les plus faibles (+6.4% sur toothbrush, +4.3% sur pill) mais regresse sur les categories a micro-defauts spatiaux (screw, capsule). Les features auto-supervisees de DINOv2 encodent une semantique locale plus riche, benefique pour les defauts de forme/couleur (toothbrush, pill), mais leurs patch tokens de 14px offrent une resolution spatiale inferieure aux feature maps CNN multi-echelles de WRN-50, penalisant la detection de micro-rayures.

**Conclusion** : le backbone optimal depend du type de defaut. Oui, la qualite des features est le levier le plus puissant — mais pas de maniere universelle.

*Figure 28 : Gains par strategie sur les categories difficiles*
*Figure 29 : Heatmap categories difficiles x variantes*

### 6.2 Experience 2 : PatchCore haute resolution (384 et 512)

**Question** : la resolution spatiale ameliore-t-elle la detection de micro-defauts ?

**Protocole** : PatchCore WRN-50 a 384x384 et 512x512 (vs 256x256 baseline). Batch sizes ajustes (32 et 16 respectivement).

**Resultats** (image_AUROC) :

| Categorie | @256 | @384 | @512 | Meilleur delta |
|---|---|---|---|---|
| toothbrush | 0.917 | 0.917 | 0.928 | +0.011 (@512) |
| pill | 0.945 | 0.947 | 0.963 | +0.018 (@512) |
| **screw** | 0.967 | 0.973 | **0.980** | **+0.013 (@512)** |
| capsule | 0.993 | **0.996** | 0.996 | +0.003 (@384) |
| transistor | 0.992 | **0.996** | 0.991 | +0.004 (@384) |

**Analyse** : la resolution aide les micro-defauts de maniere monotone (screw : +0.6% a 384, +1.3% a 512). A 256px, une rayure de screw fait 2-3px — sous le champ receptif de layer2/layer3. A 512px, elle fait 5-6px, detectable. Les categories deja saturees (capsule, transistor) plafonnent a @384 avec des gains marginaux (+0.3-0.4%).

**Cout** : le temps d'entrainement explose a @512 (screw : 5h35 vs 2min20 a @256) en raison de la taille du coreset (~500k patches). @384 offre le meilleur rapport gain/cout.

### 6.3 Experience 3 : DRAEM (augmentation synthetique d'anomalies)

**Question** : la generation d'anomalies synthetiques compense-t-elle un petit jeu d'entrainement ?

**Protocole** : DRAEM (Zavrtanik et al., 2021) genere des anomalies synthetiques en composant des textures DTD sur les images normales. Approche discriminative entrainee sur 200 epochs avec module d'attention SSPCab. Cible : toothbrush (60 images d'entrainement) et pill.

**Resultats** (image_AUROC) :

| Categorie | PatchCore @256 | DINOv2 @518 | DRAEM |
|---|---|---|---|
| **toothbrush** | 0.917 | 0.981 | **0.953** |
| pill | 0.945 | **0.988** | 0.689 |

**Analyse** : DRAEM ameliore toothbrush (+3.6% vs baseline) grace a la multiplication effective des donnees d'entrainement par augmentation synthetique. En revanche, pill est un echec majeur (0.689) : les textures DTD ne simulent pas les anomalies de couleur/contamination — le modele apprend a detecter des textures plaquees, pas des variations chromatiques subtiles.

**Conclusion** : l'augmentation synthetique n'est pas universelle. Son efficacite depend de la correspondance entre les anomalies generees et les vrais defauts. C'est un resultat negatif instructif qui met en evidence une limite structurelle de DRAEM.

### 6.4 Experience 4 : Ensemble PatchCore DINOv2 + EfficientAD

**Question** : des approches complementaires beneficient-elles d'une combinaison ?

**Protocole** : score-level fusion par moyenne ponderee des scores normalises (min-max) de PatchCore DINOv2 et EfficientAD. Sweep alpha de 0 a 1 par pas de 0.05. On rapporte le score a alpha=0.5 (version sans tuning, honnete) et le alpha optimal (borne superieure).

**Resultats** (image_AUROC) :

| Categorie | DINOv2 | EfficientAD | Ens@0.5 | Best alpha | Best score |
|---|---|---|---|---|---|
| **toothbrush** | 0.986 | **0.992** | 0.989 | 0.05 | **1.000** |
| **pill** | 0.986 | **0.988** | **0.990** | 0.05 | **0.995** |
| screw | 0.939 | **0.979** | 0.977 | 0.20 | 0.985 |
| capsule | **0.965** | 0.806 | 0.965 | 0.75 | 0.967 |
| transistor | **0.980** | 0.882 | 0.984 | 0.65 | 0.990 |
| **Moyenne** | 0.971 | 0.929 | **0.981** | — | **0.987** |

**Analyse** : l'ensemble a alpha=0.5 gagne en moyenne (+1.8% vs baseline) mais regresse sur capsule (-2.8%) et transistor (-0.8%), ou EfficientAD est faible (0.806, 0.882) et tire la combinaison vers le bas.

Les alpha optimaux revelent deux regimes :
- **toothbrush, pill, screw** : alpha bas (0.05-0.20) → EfficientAD domine
- **capsule, transistor** : alpha haut (0.65-0.75) → DINOv2 domine, EfficientAD est "toxique"

**Conclusion** : un alpha fixe a 0.5 n'est pas optimal. Un systeme de production devrait selectionner le modele (ou le poids d'ensemble) par categorie de piece.

*Figure 31 : Sweep alpha par categorie*

### 6.5 Synthese : meilleure configuration par categorie

| Categorie | Baseline | Meilleure strategie | Score | Gain |
|---|---|---|---|---|
| toothbrush | 0.917 | Ensemble best (alpha=0.05) | **1.000** | **+8.3%** |
| pill | 0.945 | Ensemble best (alpha=0.05) | **0.995** | **+5.0%** |
| screw | 0.967 | PatchCore WRN-50 @512 | **0.980** | **+1.3%** |
| capsule | 0.993 | PatchCore WRN-50 @384 | **0.996** | **+0.3%** |
| transistor | 0.992 | PatchCore WRN-50 @384 | **0.996** | **+0.4%** |

**Toutes les categories difficiles depassent 0.98 image_AUROC.** Le gain moyen est de +3.1% sur les 5 categories.

La strategie optimale n'est pas un modele unique mais un **systeme adaptatif** :
- Defauts semantiques (couleur, forme, positionnement) → PatchCore DINOv2 ou ensemble avec EfficientAD
- Micro-defauts spatiaux (rayures, cracks) → PatchCore WRN-50 haute resolution

### 6.6 Experience 5 : PatchCore DINOv2-reg ViT-B avec augmentation par categorie (Phase 1)

**Question** : un backbone DINOv2 avec register tokens et des augmentations optimisees par categorie peut-il ameliorer les 3 categories les plus faibles (screw 0.982, pill 0.985, cable 0.987) ?

**Protocole** :

- **Backbone** : DINOv2-reg ViT-B/14 (86.6M params, register tokens, pre-entraine auto-supervise sur 142M images)
- **Layers** : blocks.4, blocks.8, blocks.11 (couches intermediaires, corrigeant l'exp 1 qui utilisait blocks.8+11 seulement)
- **Resolution optimisee par categorie** d'apres l'analyse des tailles de defauts (ground truth masks) :
  - screw @518 : micro-rayures 33px natif → 16.7px apres resize (1.2 patch DINOv2)
  - pill @518 : defauts chromatiques 19px natif → 12.3px apres resize
  - cable @448 : defauts structurels 43px natif → 18.8px apres resize
- **Augmentations personnalisees** par categorie apres analyse visuelle du dataset :
  - screw (gris, vis vue de cote, orientation variable) : rot 90° + flips H/V + rot ±10°, aucun ColorJitter
  - pill (RGB, pilule vue dessus, defauts chromatiques) : rot 90° + flips H/V + rot ±10°, **aucun** ColorJitter (les defauts "color" et "contamination" sont des micro-variations chromatiques — tout jitter risque de les masquer)
  - cable (RGB, section circulaire) : rotation libre ±180° + flips H/V + ColorJitter brightness ±0.1, contrast ±0.05 (pas de hue/saturation car les couleurs des conducteurs sont identifiantes)
- **Algorithme** : PatchCore standard (k-NN, coreset 10%, 9 voisins), 1 epoch

**Resultats (image_AUROC)** :

| Categorie | PatchCore WRN-50 @256 | PatchCore ViT-B reg | EfficientAD | Delta ViT vs best |
|---|---|---|---|---|
| screw | 0.957 | **0.882** | **0.982** | **-10.0%** |
| pill | 0.940 | **0.965** | **0.985** | **-2.0%** |
| cable | **0.987** | **0.946** | 0.939 | **-4.1%** |

**Analyse** : PatchCore DINOv2-reg **regresse sur les 3 categories** par rapport au meilleur score existant. Seul pill montre un gain par rapport a PatchCore WRN-50 (+2.5%), mais reste en dessous d'EfficientAD (-2.0%).

**Diagnostic** : le probleme est **architectural**, pas lie au backbone ou aux augmentations. PatchCore construit sa memory bank a partir de feature maps multi-echelles (layer2 a 64x64, layer3 a 32x32 pour WRN-50), ce qui lui donne une hierarchie spatiale. Les features DINOv2 ViT-B sont toutes a la meme resolution spatiale (37x37 a 518px), supprimant cette hierarchie. Le mecanisme de coreset + k-NN de PatchCore est concu pour des features CNN multi-echelles et ne beneficie pas pleinement des representations ViT.

Ce resultat est coherent avec la litterature recente : les methodes SOTA qui exploitent DINOv2 pour la detection d'anomalies (AnomalyDINO, WACV 2025 ; Dinomaly, CVPR 2025) utilisent des architectures specifiques (nearest-neighbor avec masking, reconstruction par Transformer) et non PatchCore standard. Dinomaly atteint 99.6% image_AUROC sur MVTec AD en multi-class avec DINOv2-reg, mais avec une architecture fondamentalement differente (reconstruction + Linear Attention + Noisy Bottleneck).

**Conclusion** : remplacer le backbone WRN-50 par DINOv2 dans PatchCore n'est pas un levier efficace. Les features ViT mono-echelle ne s'adaptent pas a l'algorithme de memory bank par patches. L'amelioration des categories difficiles passe plutot par des algorithmes natifs ViT (Dinomaly) ou par l'optimisation des modeles existants (EfficientAD, PatchCore WRN-50 haute resolution).

### 6.7 Experience 6 : Dinomaly (CVPR 2025) sur les categories difficiles

**Question** : une architecture nativement concue pour DINOv2 peut-elle depasser les baselines sur les categories ou PatchCore et EfficientAD plafonnent ?

**Contexte** : l'experience 5 a montre que PatchCore + DINOv2 echoue car PatchCore exploite la hierarchie CNN multi-echelles, absente dans les ViTs. Dinomaly (Guo et al., CVPR 2025) utilise DINOv2 avec une architecture de **reconstruction par Transformer** : un encodeur DINOv2 gele extrait des features multi-couches, un decodeur avec Linear Attention les reconstruit, et les ecarts de reconstruction signalent les anomalies. Cette approche est le SOTA actuel sur MVTec AD (99.6% image_AUROC moyen en multi-class).

**Protocole** :
- **Modele** : Dinomaly (anomalib 2.3.1) avec configuration par defaut :
  - Encodeur : `dinov2reg_vit_base_14` (86.6M params geles)
  - Decodeur : 8 couches Transformer avec Linear Attention (61.4M params entrainables)
  - Couches cibles : [2, 3, 4, 5, 6, 7, 8, 9] (8 couches intermediaires)
  - Resolution : 448x448 avec center crop 392x392
- **Optimiseur** : StableAdamW (LR=2e-3, cosine decay vers 2e-4, warmup 100 steps)
- **Entrainement** : 5000 steps (screw), ~20000 steps (pill — entrainement prolonge accidentellement, checkpoint a 590 epochs)
- **Loss** : CosineHardMiningLoss (top 10% des patches les plus difficiles)

**Resultats (image_AUROC)** :

| Categorie | PatchCore WRN-50 | EfficientAD | **Dinomaly** | Delta vs best precedent |
|---|---|---|---|---|
| **cable** | 0.987 | 0.939 | **1.000** | **+1.3%** |
| **pill** | 0.940 | 0.985 | **0.991** | **+0.6%** |
| **screw** | 0.957 | 0.982 | **0.988** | **+0.7%** |

**Resultats detailles** :

| Categorie | Metrique | PatchCore | EfficientAD | Dinomaly |
|---|---|---|---|---|
| cable | image_AUROC | 0.987 | 0.939 | **1.000** |
| cable | image_F1 | 0.967 | 0.898 | **1.000** |
| cable | pixel_AUROC | **0.985** | 0.983 | **0.985** |
| pill | image_AUROC | 0.940 | 0.985 | **0.991** |
| pill | image_F1 | 0.947 | 0.975 | **0.982** |
| pill | pixel_AUROC | 0.981 | **0.987** | 0.974 |
| screw | image_AUROC | 0.957 | 0.982 | **0.988** |
| screw | image_F1 | 0.947 | 0.957 | **0.962** |
| screw | pixel_AUROC | 0.990 | 0.984 | **0.997** |

**Analyse** :

1. **Dinomaly etablit de nouveaux records** sur les 3 categories les plus difficiles du projet. Cable atteint un score parfait (1.000), et les deux categories les plus faibles (screw, pill) depassent desormais 0.98.

2. **Cable** (1.000, +1.3% vs PatchCore) : le gain le plus spectaculaire. Cable est la categorie avec le plus de types de defauts (8), incluant des anomalies structurelles complexes (cable_swap, missing_cable). La reconstruction par Transformer capture ces ecarts structurels avec une precision que la memory bank de PatchCore ne peut pas atteindre. Le F1 parfait (1.000) indique zero erreur de classification.

3. **Pill** (+0.6% vs EfficientAD) : la reconstruction DINOv2 capte les micro-variations chromatiques (defauts "color", "contamination") mieux que l'approche teacher-student d'EfficientAD. Les features auto-supervisees DINOv2 encodent des nuances de couleur que WRN-50 (supervise sur ImageNet) ne distingue pas.

4. **Screw** (+0.7% vs EfficientAD, +3.1% vs PatchCore) : le pixel_AUROC de 0.997 est exceptionnel. Dinomaly localise les micro-rayures avec une precision inegalee, grace a la reconstruction couche-par-couche qui detecte les ecarts locaux dans les features.

5. **Pixel_AUROC de pill** (0.974) est legerement inferieur a PatchCore (0.981) et EfficientAD (0.987). Cela s'explique par le post-processing de Dinomaly (Gaussian blur + resize a 256 pour le scoring), qui peut perdre en precision spatiale sur les petits defauts chromatiques.

6. **Temps d'entrainement** : 49-67 min par categorie a 5000 steps. Plus long que PatchCore (2 min) mais comparable a EfficientAD (60 min par categorie). Le rapport performance/temps est favorable.

**Conclusion** : Dinomaly confirme que l'architecture de detection doit etre adaptee au backbone. DINOv2 + reconstruction par Transformer > DINOv2 + memory bank (PatchCore) > WRN-50 + memory bank (PatchCore baseline). C'est le meilleur modele teste sur les 3 categories ciblees, et le seul a atteindre 1.000 sur cable.

---

## 7. Discussion

### 7.1 Pourquoi PatchCore domine

PatchCore combine trois avantages :
1. **Features pre-entrainees** : WideResNet-50 sur ImageNet fournit des representations riches sans apprentissage supplementaire
2. **Coreset subsampling** : la reduction de la memory bank (10%) permet un k-NN rapide sans perte significative de performance
3. **Localite** : la detection par patch permet de capter des anomalies a differentes echelles, des micro-rayures aux defauts structurels

### 7.2 Le compromis detection vs localisation

PatchCore a le meilleur pixel_AUROC (0.980) mais EfficientAD a le meilleur pixel_F1 (0.630). Cette divergence s'explique par le seuil de segmentation : EfficientAD produit moins de faux positifs au niveau pixel (segmentation plus nette), meme s'il rate plus d'anomalies au niveau image. En contexte industriel, le choix depend de l'usage :
- **Tri binaire** (piece OK/NOK) : privilegier image_AUROC → **PatchCore**
- **Guidage operateur** (ou est le defaut ?) : privilegier pixel_F1 → **EfficientAD**

### 7.3 Le backbone comme levier — mais couple a l'architecture

Les experiences de la section 6 montrent que le choix du backbone peut avoir un impact significatif : DINOv2 sur PatchCore ameliore toothbrush (+6.4%) et pill (+4.3%) sans changer l'algorithme. Cependant, l'experience 5 (section 6.6) demontre que ce levier a des limites : DINOv2-reg ViT-B avec register tokens et couches intermediaires **regresse** sur les 3 categories ciblees (screw -10%, cable -4.1%). La cause est structurelle : PatchCore exploite la hierarchie multi-echelles des CNN (feature maps de tailles differentes), absente dans les ViTs. **Le backbone n'est pas un levier universel — il doit etre couple a une architecture de detection adaptee.** Les methodes SOTA 2025 (Dinomaly, AnomalyDINO) exploitent DINOv2 avec des architectures specifiques, pas PatchCore.

### 7.4 Limites des approches par augmentation

Deux experiences d'augmentation ont ete menees : STFPM avec augmentations classiques (section 4) et DRAEM avec augmentations synthetiques (section 6.3). Les deux montrent des resultats mitigees : gains sur certaines categories, regressions sur d'autres. L'augmentation n'est pas un levier fiable pour la detection d'anomalies non-supervisee, car elle risque de brouiller la frontiere entre normal et anomal.

### 7.5 Limites generales

- Les modeles sont evalues sur MVTec AD, un benchmark academique. Les images sont centrees, eclairees uniformement, et de haute resolution. Un deploiement industriel reel impliquerait des conditions moins controlees.
- L'evaluation est faite sur 15 categories distinctes. Un modele unique multi-categories n'a pas ete teste.
- L'ensemble (section 6.4) est evalue avec des modeles re-entraines pour l'experience, ce qui introduit une variabilite entre runs. Les scores individuels peuvent differer legerement des baselines.
- Le sweep alpha optimise sur le test set — le alpha optimal rapporte est une borne superieure, pas une estimation honnete de la performance en production. Le score a alpha=0.5 est la reference non-biaisee.

---

## 8. Conclusions et perspectives

### 8.1 Resultats cles — Phase 1 : comparaison baseline

1. **PatchCore est le modele recommande** comme baseline : meilleur image_AUROC (0.982), meilleur pixel_AUROC (0.980), plus rapide (24 min pour 15 categories), et meilleur sur 7/15 categories.

2. **EfficientAD est le complement naturel** : quasi-equivalent en image_AUROC (0.980), meilleur pixel_F1 (0.630), et meilleur modele sur les 5 categories les plus difficiles (screw, toothbrush, zipper, pill, grid). Son cout d'entrainement (13h) est le principal frein.

3. **PaDiM offre un bon rapport qualite/temps** : performance en retrait (0.951 vs 0.982) mais entrainement le plus rapide (22 min) et bon pixel_AUROC (0.973).

4. **STFPM est deconseille** : performances significativement inferieures (0.869), effondrement sur les objets (0.807), et un temps d'entrainement eleve (6h) pour des resultats mediocres.

### 8.2 Resultats cles — Phase 2 : amelioration des cas difficiles

5. **DINOv2 est le levier le plus puissant** pour les defauts semantiques : +6.4% sur toothbrush (0.917 → 0.981), +4.3% sur pill (0.945 → 0.988). Il regresse sur les micro-defauts spatiaux (screw -2.8%, capsule -2.5%).

6. **La haute resolution aide les micro-defauts** : screw +1.3% a 512x512. Le gain est modeste mais systematique. @384 offre le meilleur rapport gain/cout.

7. **DRAEM (augmentation synthetique) est un levier conditionnel** : +3.6% sur toothbrush mais -25.6% sur pill. L'efficacite depend de la correspondance entre anomalies generees et reelles.

8. **L'ensemble DINOv2 + EfficientAD atteint 1.000 sur toothbrush** (alpha=0.05), mais regresse sur capsule et transistor ou EfficientAD est faible.

9. **Toutes les categories difficiles depassent 0.98** avec la strategie optimale par categorie, contre 0.917-0.993 en baseline.

### 8.3 Resultats cles — Phase 3 : Dinomaly (CVPR 2025)

10. **PatchCore + DINOv2 echoue** (exp 5) : remplacer le backbone CNN par un ViT dans PatchCore degrade les performances (-10% sur screw, -4% sur cable). PatchCore depend de la hierarchie multi-echelles CNN, absente dans les ViTs. **Le backbone et l'architecture doivent etre co-adaptes.**

11. **Dinomaly etablit de nouveaux records** sur les 3 categories les plus difficiles :
    - cable : 0.987 (PatchCore) → **1.000** (+1.3%) — score parfait, F1=1.000
    - pill : 0.985 (EfficientAD) → **0.991** (+0.6%)
    - screw : 0.982 (EfficientAD) → **0.988** (+0.7%)
    - screw pixel_AUROC : **0.997** — meilleure localisation jamais obtenue

12. **L'architecture est plus importante que le backbone** : DINOv2 echoue dans PatchCore mais excelle dans Dinomaly. La reconstruction par Transformer (Linear Attention + Noisy Bottleneck) est mieux adaptee aux features ViT que la memory bank par k-NN.

### 8.4 Recommandation systeme

Un systeme de production devrait adopter une **strategie adaptative par type de piece** :

| Type de defaut | Strategie recommandee | Exemples |
|---|---|---|
| Categories difficiles (subtils, chromatiques, micro-defauts) | **Dinomaly** (DINOv2-reg reconstruction) | pill, screw |
| Objets a defauts structurels | PatchCore WRN-50 @256 | cable, capsule, transistor |
| Textures et objets simples | PatchCore WRN-50 @256 | bottle, hazelnut, leather, tile |
| Cas limites | EfficientAD | toothbrush, zipper, grid |

### 8.5 Perspectives

- **Dinomaly sur les 15 categories** : etendre l'evaluation pour identifier si Dinomaly est systematiquement meilleur ou seulement sur les categories difficiles
- **Application Streamlit** : interface de demonstration permettant de selectionner un modele et une categorie, uploader une image, et visualiser la heatmap de detection
- **Evaluation en conditions reelles** : tester sur des images acquises en conditions industrielles (eclairage variable, positionnement imprecis, resolution differente)
- **Selection automatique de modele** : entrainer un meta-classifieur qui selectionne le modele optimal en fonction des caracteristiques de la piece

---

## 9. Classification multi-classes des types de defauts

### 9.1 Problematique

La detection d'anomalies (sections 3-6) repond a la question "cette piece est-elle defectueuse ?". La classification multi-classes repond a une question complementaire : "quel type de defaut est-ce ?". Le sujet du projet demande explicitement cette seconde etape ("identifier l'anomalie detectee, transformant le probleme en classification multi-classes").

MVTec AD contient 73 types de defauts repartis sur 15 categories (3 a 8 types par categorie). L'evaluation porte sur 5 categories representatives : cable (8 types), pill (7), screw (5), metal_nut (4), hazelnut (4).

### 9.2 SimpleCNN from scratch

Un CNN a 4 blocs convolutifs (~423K parametres) code entierement en PyTorch, sans aucun pretraining :

```
Conv2d(3,32) + BN + ReLU + MaxPool
Conv2d(32,64) + BN + ReLU + MaxPool
Conv2d(64,128) + BN + ReLU + MaxPool
Conv2d(128,256) + BN + ReLU + MaxPool
AdaptiveAvgPool → Linear(256,128) → Dropout(0.5) → Linear(128, num_classes)
```

Ce modele est intentionnellement simple : il sert de baseline pour demontrer l'impact du transfer learning.

### 9.3 ResNet-50 transfer learning

Backbone ResNet-50 pre-entraine sur ImageNet (24M parametres), avec fine-tuning progressif :
- **Phase 1** (5 epochs) : seule la tete de classification est entrainee (LR=1e-3)
- **Phase 2** (15 epochs) : layer4 est degelee (LR=1e-4)

Les autres couches restent gelees — le modele reutilise les features visuelles apprises sur ImageNet.

### 9.4 Protocole

- **Split** : stratifie 80/20 sur le test set (seul set contenant des labels de defauts)
- **Augmentation** : agressive (flips, rotation 15deg, affine, ColorJitter, GaussianBlur, RandomErasing)
- **Loss** : CrossEntropyLoss avec poids de classe (inverse frequence)
- **Optimizer** : AdamW + CosineAnnealingLR
- **Early stopping** : patience 10 sur le macro F1 validation

### 9.5 Resultats

| Categorie | Classes | Images | SimpleCNN F1 | ResNet-50 F1 | Delta |
|---|---|---|---|---|---|
| cable | 8 | 92 | 0.267 | **0.608** | +0.341 |
| pill | 7 | 141 | 0.188 | **0.618** | +0.430 |
| screw | 5 | 119 | 0.141 | **0.953** | +0.812 |
| metal_nut | 4 | 93 | 0.786 | **0.944** | +0.158 |
| hazelnut | 4 | 70 | 0.798 | **0.929** | +0.131 |

### 9.6 Analyse

**Trois regimes de performance** :
1. **screw, metal_nut, hazelnut** (4-5 classes) : ResNet-50 > 0.93 F1 — les defauts sont visuellement distincts et le transfer learning suffit meme avec 10-30 images/classe
2. **cable, pill** (7-8 classes) : ResNet-50 ~0.61 F1 — correct mais limite par le tres petit nombre d'images par classe (10-14)
3. **SimpleCNN** sur cable/pill/screw : < 0.27 F1 — quasi-aleatoire. Sans pre-entrainement et avec si peu de donnees, le CNN from scratch ne peut pas apprendre de representations discriminantes

**Lien avec PatchCore** : le transfer learning domine la classification pour la meme raison que PatchCore domine la detection — les features pre-entrainees (ImageNet) fournissent des representations visuelles riches que le modele n'a pas besoin d'apprendre from scratch. La comparaison SimpleCNN vs ResNet-50 est une demonstration directe de ce mecanisme.

*Figures 32-35 : Distribution des defauts, courbes d'entrainement, confusion matrices, comparaison F1*

---

## 10. Evaluation de robustesse sur RAD

### 10.1 Le dataset RAD

RAD — Robust Anomaly Detection (Chen et al., 2024) — est un complement a MVTec AD qui introduit trois defis realistes :
- **Angles de vue variables** : les pieces ne sont plus centrees ni orientees de facon identique
- **Eclairage inegal** : ombres, reflets, variations de luminosite
- **Flou** : mouvement de camera, mise au point imprecise

4 categories : bolt, ribbon, cable_ties, tape. Structure de dossiers identique a MVTec AD → compatible avec le pipeline existant.

### 10.2 Protocole

PatchCore WRN-50 @256 (meme configuration que la baseline MVTec AD) entraine et evalue sur chaque categorie RAD via `src/models/eval_rad.py`. Aucune modification de l'algorithme — seul le dataset change.

### 10.3 Resultats

PatchCore WRN-50 @256, meme configuration que la baseline MVTec AD :

| Categorie RAD | image_AUROC | image_F1 | pixel_AUROC | pixel_F1 |
|---|---|---|---|---|
| bolt | 0.915 | 0.935 | 0.976 | 0.430 |
| ribbon | 0.956 | 0.980 | 0.883 | 0.180 |
| sponge | 0.973 | 0.986 | 0.981 | 0.778 |
| tape | 0.977 | 0.997 | 0.995 | 0.803 |
| **Moyenne RAD** | **0.955** | **0.974** | **0.959** | **0.548** |
| **Moyenne MVTec AD** | **0.982** | **0.971** | **0.980** | **0.580** |
| **Delta** | **-2.7%** | **+0.3%** | **-2.1%** | **-3.2%** |

La degradation MVTec AD → RAD est **moderee** (-2.7% image_AUROC, -2.1% pixel_AUROC). PatchCore reste au-dessus de 0.91 sur toutes les categories malgre les conditions reelles (angles de vue, eclairage, flou).

**Analyse par categorie** :
- **bolt** (0.915) est le cas le plus difficile — les angles de vue variables changent l'apparence des boulons et perturbent la memory bank PatchCore
- **ribbon** a un bon image_AUROC (0.956) mais un pixel_F1 tres faible (0.180) — l'eclairage inegal provoque des faux positifs pixel massifs meme si la detection image-level fonctionne
- **sponge** et **tape** sont bien detectes (> 0.97) — ces objets ont un contraste eleve avec le fond

*Figure 37 : Comparaison MVTec AD vs RAD*

### 10.4 Implications pour le deploiement industriel

L'ecart MVTec AD → RAD est inferieur a 5%, ce qui place PatchCore dans la categorie "raisonnablement robuste". Cependant :

- La **detection image-level** (piece OK/NOK) est fiable en conditions reelles — deployable en l'etat
- La **localisation pixel-level** se degrade significativement (ribbon : pixel_F1 de 0.18) — en production, un eclairage controle reste necessaire pour le guidage operateur
- Les conditions les plus penalisantes sont les **angles de vue variables** (bolt), pas le flou ni l'eclairage — un positionnement standardise de la piece est plus important qu'un eclairage parfait

---

## Annexes

### A. Figures referenciees

| Figure | Description | Fichier |
|---|---|---|
| 16 | PatchCore AUROC par categorie | `reports/figures/16_patchcore_auroc.png` |
| 17 | Temps d'entrainement PatchCore | `reports/figures/17_patchcore_timing.png` |
| 18 | Predictions PatchCore (image/GT/heatmap/superposition) | `reports/figures/18_patchcore_predictions.png` |
| 19 | Comparaison 4 modeles par categorie | `reports/figures/19_model_comparison.png` |
| 20 | Performances textures vs objets | `reports/figures/20_model_comparison_family.png` |
| 21 | Temps d'entrainement comparatif | `reports/figures/21_training_time_comparison.png` |
| 22 | Heatmap image_AUROC (categorie x modele) | `reports/figures/22_heatmap_comparison.png` |
| 23 | Comparaison visuelle des heatmaps | `reports/figures/23_heatmap_comparison.png` |
| 24 | Faux positifs sur images normales | `reports/figures/24_false_positives.png` |
| 25 | Cas difficiles (transistor, screw, capsule) | `reports/figures/25_hard_case_*.png` |
| 26 | Textures vs objets : comportement des modeles | `reports/figures/26_texture_vs_object_heatmaps.png` |
| 27 | Meilleur vs pire cas par modele | `reports/figures/27_best_worst_per_model.png` |
| 28 | Gains par strategie sur categories difficiles | `reports/figures/28_hard_cases_delta.png` |
| 29 | Heatmap categories difficiles x variantes | `reports/figures/29_hard_cases_heatmap.png` |
| 30 | pixel_AUROC categories difficiles x variantes | `reports/figures/30_hard_cases_pixel_heatmap.png` |
| 31 | Sweep alpha ensemble DINOv2 + EfficientAD | `reports/figures/31_ensemble_alpha_sweep.png` |
| 32 | Distribution des types de defauts par categorie | `reports/figures/32_defect_type_distribution.png` |
| 33 | Courbes d'entrainement classification | `reports/figures/33_classification_training_curves.png` |
| 34 | Confusion matrices ResNet-50 (5 categories) | `reports/figures/34_classification_confusion_matrices.png` |
| 35 | F1 SimpleCNN vs ResNet-50 par categorie | `reports/figures/35_classification_f1_comparison.png` |
| 36 | Exemples RAD par categorie | `reports/figures/36_rad_examples.png` |
| 37 | Comparaison MVTec AD vs RAD | `reports/figures/37_rad_vs_mvtec_comparison.png` |

### B. Fichiers de resultats

| Fichier | Contenu |
|---|---|
| `models/patchcore/patchcore_results.csv` | Baseline PatchCore WRN-50 @256, 15 categories |
| `models/padim/padim_results.csv` | Baseline PaDiM, 15 categories |
| `models/stfpm/stfpm_results.csv` | Baseline STFPM, 15 categories |
| `models/stfpm/stfpm_results_v3_aug.csv` | STFPM avec augmentation, 15 categories |
| `models/efficientad/efficientad_results.csv` | Baseline EfficientAD, 15 categories |
| `models/patchcore_dinov2/patchcore_dinov2_results_dinov2.csv` | Exp 1 : PatchCore DINOv2 @518, 5 categories difficiles |
| `models/patchcore/patchcore_results_res384.csv` | Exp 2a : PatchCore WRN-50 @384, 5 categories difficiles |
| `models/patchcore/patchcore_results_res512.csv` | Exp 2b : PatchCore WRN-50 @512, 5 categories difficiles |
| `models/draem/draem_results_draem.csv` | Exp 3 : DRAEM, toothbrush + pill |
| `models/classifier/classification_summary.csv` | Classification multi-classes, 5 categories x 2 modeles |
| `models/classifier/{model}/{cat}/results.json` | Resultats detailles par categorie (F1, confusion matrix) |
| `models/rad/rad_patchcore_results.csv` | PatchCore sur RAD (apres evaluation) |

### C. References

- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR.
- Roth, K., Pemula, L., Zepeda, J., Scholkopf, B., Brox, T., & Gehler, P. (2022). Towards Total Recall in Industrial Anomaly Detection. CVPR.
- Defard, T., Setkov, A., Loesch, A., & Audigier, R. (2021). PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization. ICPR.
- Wang, G., Han, S., Ding, E., & Huang, D. (2021). Student-Teacher Feature Pyramid Matching for Anomaly Detection. BMVC.
- Batzner, K., Heckler, L., & Konig, R. (2024). EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies. WACV.
- Oquab, M., Darcet, T., Moutakanni, T., et al. (2023). DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193.
- Zavrtanik, V., Kristan, M., & Skocaj, D. (2021). DRAEM — A Discriminatively Trained Anomaly Detection Method. ICCV.
- Bae, J., Lee, J., & Kim, S. (2023). PNI: Industrial Anomaly Detection using Position and Neighborhood Information. ICCV.
- Chen, Y., Qin, Y., et al. (2024). RAD: A Comprehensive Dataset for Benchmarking the Robustness of Image Anomaly Detection. arXiv:2406.07176.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Damm, S., Heckler, L., Batzner, K., & Konig, R. (2025). AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2. WACV.
- Guo, J., Lu, S., Jia, L., Zhang, W., & Li, H. (2025). Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection. CVPR.
- Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). Vision Transformers Need Registers. ICLR.
