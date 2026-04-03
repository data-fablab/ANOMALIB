"""
Application Streamlit — Detection d'anomalies sur pieces industrielles.

Usage :
    streamlit run src/streamlit/app.py

3 onglets :
1. Detection d'anomalies : upload image → PatchCore → heatmap
2. Classification de defaut : upload image anomale → ResNet-50 → type de defaut
3. Resultats : tableaux comparatifs, RAD, figures
"""

import streamlit as st
import numpy as np
import pandas as pd
import torch
import json
import os
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# --- Config ---
st.set_page_config(
    page_title="Detection d'anomalies — Pieces industrielles",
    page_icon="🔍",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

import sys
sys.path.insert(0, str(PROJECT_ROOT))
from src.features.build_features import ALL_CATEGORIES

CLASSIFICATION_CATEGORIES = ["cable", "pill", "screw", "metal_nut", "hazelnut"]


# ============================================================
# Cache : chargement des modeles
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Mapping modele → structure de checkpoints
MODEL_CHECKPOINT_CONFIGS = {
    "PatchCore": {
        "base_dir": "patchcore",
        "class_name": "Patchcore",
        "module": "anomalib.models",
        "import_name": "Patchcore",
    },
    "EfficientAD": {
        "base_dir": "efficientad",
        "class_name": "EfficientAd",
        "module": "anomalib.models",
        "import_name": "EfficientAd",
    },
    "Dinomaly": {
        "base_dir": "dinomaly_v2",
        "class_name": "Dinomaly",
        "module": "anomalib.models.image",
        "import_name": "Dinomaly",
    },
}


def _find_checkpoint(category, model_name="PatchCore"):
    """Trouve le dernier checkpoint pour une categorie et un modele."""
    config = MODEL_CHECKPOINT_CONFIGS.get(model_name)
    if config is None:
        return None
    base = MODELS_DIR / config["base_dir"] / category / config["class_name"] / "MVTecAD" / category
    if not base.exists():
        return None
    versions = sorted([d for d in base.iterdir() if d.is_dir() and d.name.startswith("v")])
    if not versions:
        latest = base / "latest" / "weights" / "lightning" / "model.ckpt"
        return latest if latest.exists() else None
    ckpt = versions[-1] / "weights" / "lightning" / "model.ckpt"
    return ckpt if ckpt.exists() else None


def get_available_models(category):
    """Retourne la liste des modeles ayant un checkpoint pour cette categorie."""
    available = []
    for model_name in MODEL_CHECKPOINT_CONFIGS:
        if _find_checkpoint(category, model_name) is not None:
            available.append(model_name)
    return available


@st.cache_resource
def load_anomaly_model(category, model_name="PatchCore"):
    """Charge un modele anomalib depuis un checkpoint."""
    import warnings, logging, importlib
    warnings.filterwarnings("ignore")
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    logging.getLogger("anomalib").setLevel(logging.ERROR)

    from torchvision.transforms import v2

    config = MODEL_CHECKPOINT_CONFIGS[model_name]
    ckpt = _find_checkpoint(category, model_name)
    if ckpt is None:
        return None, None

    mod = importlib.import_module(config["module"])
    model_cls = getattr(mod, config["import_name"])
    model = model_cls.load_from_checkpoint(str(ckpt), weights_only=False)
    model.to(DEVICE)
    model.eval()

    # Calibration heatmap sur quelques images normales
    img_size = 256 if model_name != "Dinomaly" else 448
    transform = v2.Compose([
        v2.Resize((img_size, img_size)), v2.ToTensor(),
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    good_dir = DATA_DIR / category / "test" / "good"
    max_scores = []
    if good_dir.exists():
        good_images = sorted(good_dir.glob("*.png"))[:5]
        for img_path in good_images:
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                out = model.model(tensor)
            if out.anomaly_map is not None:
                max_scores.append(out.anomaly_map.squeeze().cpu().numpy().max())

    normal_max = max(max_scores) if max_scores else 30.0
    scale_max = normal_max * 2.5

    return model, scale_max


@st.cache_resource
def load_classifier(category):
    """Charge le classifieur ResNet-50 pour une categorie."""
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.models.classifier import ResNet50Transfer

    json_path = MODELS_DIR / "classifier" / "resnet50" / category / "results.json"
    if not json_path.exists():
        return None, None, None

    with open(json_path) as f:
        meta = json.load(f)

    num_classes = meta["num_classes"]
    class_names = meta["class_names"]

    model = ResNet50Transfer(num_classes, freeze_backbone=False)
    weights_path = MODELS_DIR / "classifier" / "resnet50" / category / "best_model.pth"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    return model, class_names, meta


def preprocess_image_for_detection(image_pil):
    """Prepare une image PIL pour anomalib (tensor normalise 256x256)."""
    from torchvision.transforms import v2
    transform = v2.Compose([
        v2.Resize((256, 256)),
        v2.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image_pil).unsqueeze(0)


def preprocess_image_for_classification(image_pil):
    """Prepare une image PIL pour le classifieur (tensor 224x224 normalise)."""
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image_pil).unsqueeze(0)


# ============================================================
# Onglet 1 : Detection d'anomalies
# ============================================================

def tab_detection():
    st.header("Detection d'anomalies")
    st.markdown(
        "Upload une image ou selectionnez-en une dans le test set. "
        "Le modele produit une **heatmap d'anomalie** localisant les defauts."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        category = st.selectbox("Categorie", ALL_CATEGORIES, index=0)

        available_models = get_available_models(category)
        if not available_models:
            st.error(f"Aucun modele entraine pour {category}.")
            return
        model_name = st.selectbox("Modele", available_models, index=0)

        uploaded = st.file_uploader("Image (.png, .jpg)", type=["png", "jpg", "jpeg", "bmp"],
                                     key="detection_upload")

        use_sample = st.checkbox("Utiliser une image du test set")
        sample_image = None
        if use_sample:
            test_dir = DATA_DIR / category / "test"
            if test_dir.exists():
                defect_types = sorted([d.name for d in test_dir.iterdir()
                                       if d.is_dir()])
                defect_type = st.selectbox("Type", defect_types)
                sample_dir = test_dir / defect_type
                if sample_dir.exists():
                    images = sorted(sample_dir.glob("*.png"))
                    if images:
                        sample_idx = st.slider("Image", 0, len(images) - 1, 0)
                        sample_image = images[sample_idx]

    with col2:
        image_pil = None
        if uploaded is not None:
            image_pil = Image.open(uploaded).convert("RGB")
        elif sample_image is not None:
            image_pil = Image.open(sample_image).convert("RGB")

        if image_pil is not None:
            with st.spinner(f"Chargement de {model_name} ({category})..."):
                result = load_anomaly_model(category, model_name)
                if result[0] is None:
                    st.error(f"Impossible de charger {model_name} pour {category}.")
                    return
                model, scale_max = result

            with st.spinner("Inference..."):
                img_size = 256 if model_name != "Dinomaly" else 448
                from torchvision.transforms import v2
                transform = v2.Compose([
                    v2.Resize((img_size, img_size)), v2.ToTensor(),
                    v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])
                input_tensor = transform(image_pil).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    raw_output = model.model(input_tensor)

                pred_score = raw_output.pred_score.item() if hasattr(raw_output, 'pred_score') and raw_output.pred_score is not None else 0
                anomaly_map = raw_output.anomaly_map.squeeze().cpu().numpy() if hasattr(raw_output, 'anomaly_map') and raw_output.anomaly_map is not None else None

            # Affichage
            if anomaly_map is not None:
                cols = st.columns(3)
            else:
                cols = st.columns(2)

            with cols[0]:
                st.image(image_pil, caption="Image originale", use_container_width=True)

            if anomaly_map is not None:
                amap_norm = np.clip(anomaly_map / scale_max, 0, 1)
                heatmap = cm.jet(amap_norm)[:, :, :3]
                heatmap_uint8 = (heatmap * 255).astype(np.uint8)

                with cols[1]:
                    st.image(heatmap_uint8, caption="Heatmap d'anomalie", use_container_width=True)

                img_resized = image_pil.resize((anomaly_map.shape[1], anomaly_map.shape[0]))
                img_array = np.array(img_resized).astype(float) / 255.0
                overlay = 0.6 * img_array + 0.4 * heatmap
                overlay = np.clip(overlay, 0, 1)
                overlay_uint8 = (overlay * 255).astype(np.uint8)

                with cols[2]:
                    st.image(overlay_uint8, caption="Superposition", use_container_width=True)

            st.metric("Score d'anomalie", f"{pred_score:.4f}",
                      help=f"Modele: {model_name}")

            # Ground truth si disponible
            if sample_image and "good" not in str(sample_image):
                gt_dir = DATA_DIR / category / "ground_truth"
                defect_name = sample_image.parent.name
                mask_path = gt_dir / defect_name / (sample_image.stem + "_mask.png")
                if mask_path.exists():
                    mask = Image.open(mask_path)
                    st.image(mask, caption="Ground truth mask", width=256)
        else:
            st.info("Choisissez une image (upload ou test set)")


# ============================================================
# Onglet 2 : Classification multi-classes
# ============================================================

def tab_classification():
    st.header("Classification multi-classes — Type de defaut")
    st.markdown(
        "Etant donne une image **anomale**, le classifieur ResNet-50 (transfer learning) "
        "identifie le type de defaut parmi les types connus de la categorie."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        category = st.selectbox("Categorie", CLASSIFICATION_CATEGORIES, index=0,
                                key="classif_cat")
        uploaded = st.file_uploader("Image anomale (.png, .jpg)", type=["png", "jpg", "jpeg", "bmp"],
                                     key="classif_upload")

        use_sample = st.checkbox("Utiliser une image du test set", key="classif_sample")
        sample_image = None
        sample_defect = None
        if use_sample:
            test_dir = DATA_DIR / category / "test"
            if test_dir.exists():
                defect_types = sorted([d.name for d in test_dir.iterdir()
                                       if d.is_dir() and d.name != "good"])
                sample_defect = st.selectbox("Type de defaut", defect_types, key="classif_defect")
                sample_dir = test_dir / sample_defect
                if sample_dir.exists():
                    images = sorted(sample_dir.glob("*.png"))
                    if images:
                        sample_idx = st.slider("Image", 0, len(images) - 1, 0, key="classif_slider")
                        sample_image = images[sample_idx]

    with col2:
        image_pil = None
        if uploaded is not None:
            image_pil = Image.open(uploaded).convert("RGB")
        elif sample_image is not None:
            image_pil = Image.open(sample_image).convert("RGB")

        if image_pil is not None:
            model, class_names, meta = load_classifier(category)
            if model is None:
                st.error(f"Pas de classifieur entraine pour {category}. "
                         f"Lancer : python -m src.models.train_classifier --model resnet50 --categories {category}")
                return

            with st.spinner("Classification..."):
                input_tensor = preprocess_image_for_classification(image_pil)
                with torch.no_grad():
                    logits = model(input_tensor)
                    probs = torch.softmax(logits, dim=1).squeeze().numpy()

            col_img, col_res = st.columns(2)

            with col_img:
                caption = f"Image ({sample_defect})" if sample_defect else "Image uploadee"
                st.image(image_pil, caption=caption, use_container_width=True)

            with col_res:
                pred_idx = probs.argmax()
                pred_name = class_names[pred_idx]
                pred_conf = probs[pred_idx]

                st.metric("Prediction", pred_name, f"{pred_conf:.1%} confiance")

                if sample_defect:
                    if pred_name == sample_defect:
                        st.success(f"Correct ! (vrai : {sample_defect})")
                    else:
                        st.error(f"Erreur (vrai : {sample_defect})")

                # Bar chart des probabilites
                fig, ax = plt.subplots(figsize=(6, max(3, len(class_names) * 0.4)))
                sorted_idx = np.argsort(probs)
                colors = ["#e74c3c" if class_names[i] == pred_name else "#3498db" for i in sorted_idx]
                ax.barh([class_names[i] for i in sorted_idx], probs[sorted_idx], color=colors, alpha=0.85)
                ax.set_xlabel("Probabilite")
                ax.set_xlim(0, 1)
                ax.set_title(f"Prediction ({category})")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with st.expander("Details du modele"):
                st.write(f"**Modele** : ResNet-50 Transfer Learning")
                st.write(f"**Classes** : {len(class_names)}")
                st.write(f"**Macro F1 (validation)** : {meta['val_macro_f1']:.4f}")
                st.write(f"**F1 par classe** :")
                for name, f1 in sorted(meta["per_class_f1"].items(), key=lambda x: x[1], reverse=True):
                    st.write(f"  - {name}: {f1:.4f}")
        else:
            st.info("Choisissez une image anomale (upload ou test set)")


# ============================================================
# Onglet 3 : Resultats et comparaisons
# ============================================================

def tab_results():
    st.header("Resultats et comparaisons")

    sub_tab = st.radio("Section", [
        "Synthese globale",
        "Comparaison modeles (MVTec AD)",
        "Amelioration cas difficiles",
        "Classification multi-classes",
        "Robustesse RAD",
    ], horizontal=True)

    if sub_tab == "Synthese globale":
        st.subheader("Meilleur modele par categorie — Synthese globale")

        # Charger tous les resultats disponibles
        all_results = {}
        for name, filename in [("PatchCore", "patchcore/patchcore_results.csv"),
                                ("PaDiM", "padim/padim_results.csv"),
                                ("EfficientAD", "efficientad/efficientad_results.csv"),
                                ("STFPM", "stfpm/stfpm_results.csv")]:
            path = MODELS_DIR / filename
            if path.exists():
                all_results[name] = pd.read_csv(str(path)).set_index("category")

        # Resultats Dinomaly (3 categories)
        dinomaly_cats = {}
        for cat in ["cable", "pill", "screw"]:
            ckpt = _find_checkpoint(cat, "Dinomaly")
            if ckpt:
                dinomaly_cats[cat] = True

        dinomaly_scores = {
            "cable": {"image_AUROC": 1.0000, "image_F1Score": 1.0000, "pixel_AUROC": 0.9847, "pixel_F1Score": 0.7323},
            "pill": {"image_AUROC": 0.9910, "image_F1Score": 0.9821, "pixel_AUROC": 0.9737, "pixel_F1Score": 0.6784},
            "screw": {"image_AUROC": 0.9883, "image_F1Score": 0.9623, "pixel_AUROC": 0.9967, "pixel_F1Score": 0.5715},
        }

        if all_results:
            # Choix de la metrique
            metric_choice = st.radio("Metrique", [
                "image_AUROC (detection)",
                "image_F1Score (detection)",
                "pixel_AUROC (localisation)",
                "pixel_F1Score (localisation)",
            ], horizontal=True)
            metric_col = metric_choice.split(" ")[0]

            rows = []
            for cat in ALL_CATEGORIES:
                scores = {}
                for model_name, df in all_results.items():
                    if cat in df.index and metric_col in df.columns:
                        scores[model_name] = df.loc[cat, metric_col]
                if cat in dinomaly_scores and metric_col in dinomaly_scores[cat]:
                    scores["Dinomaly"] = dinomaly_scores[cat][metric_col]

                best_score = max(scores.values()) if scores else 0
                best_model = max(scores, key=scores.get) if scores else "-"
                gap = 1.0 - best_score

                row = {"Categorie": cat}
                for m in ["PatchCore", "PaDiM", "STFPM", "EfficientAD", "Dinomaly"]:
                    row[m] = f"{scores[m]:.4f}" if m in scores else "-"
                row["Best"] = f"{best_score:.4f}"
                row["Modele"] = best_model
                row["Gap"] = f"{gap:.4f}" if gap > 0.0005 else "~0"
                rows.append(row)

            df_summary = pd.DataFrame(rows)
            st.dataframe(df_summary, use_container_width=True, hide_index=True)

            # Metriques globales
            best_scores = [float(r["Best"]) for r in rows]

            col1, col2, col3 = st.columns(3)
            col1.metric(f"Moyenne best-per-cat ({metric_col})", f"{np.mean(best_scores):.4f}")
            col2.metric("Categories a 1.000", f"{sum(1 for s in best_scores if s >= 0.9995)}/15")
            col3.metric("Min (pire categorie)", f"{min(best_scores):.4f}")

            # Repartition des modeles gagnants
            st.subheader("Repartition des meilleurs modeles")
            winner_counts = df_summary["Modele"].value_counts()
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = {"PatchCore": "#3498db", "EfficientAD": "#e74c3c", "Dinomaly": "#2ecc71",
                       "PaDiM": "#f39c12", "STFPM": "#9b59b6"}
            ax.barh(winner_counts.index, winner_counts.values,
                    color=[colors.get(m, "#95a5a6") for m in winner_counts.index])
            ax.set_xlabel("Nombre de categories")
            ax.set_title("Meilleur modele par categorie (image_AUROC)")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    elif sub_tab == "Comparaison modeles (MVTec AD)":
        st.subheader("4 modeles baseline sur 15 categories MVTec AD")

        results = {}
        for name, filename in [("PatchCore", "patchcore/patchcore_results.csv"),
                                ("PaDiM", "padim/padim_results.csv"),
                                ("EfficientAD", "efficientad/efficientad_results.csv"),
                                ("STFPM", "stfpm/stfpm_results.csv")]:
            path = MODELS_DIR / filename
            if path.exists():
                results[name] = pd.read_csv(str(path))

        if results:
            summary_data = []
            for model_name, df in results.items():
                row = {"Modele": model_name, "image_AUROC": f"{df['image_AUROC'].mean():.4f}"}
                if 'pixel_AUROC' in df.columns:
                    row["pixel_AUROC"] = f"{df['pixel_AUROC'].mean():.4f}"
                if 'pixel_F1Score' in df.columns:
                    row["pixel_F1"] = f"{df['pixel_F1Score'].mean():.4f}"
                summary_data.append(row)
            st.table(pd.DataFrame(summary_data))

        fig_path = FIGURES_DIR / "22_heatmap_comparison.png"
        if fig_path.exists():
            st.image(str(fig_path), caption="Heatmap image_AUROC par categorie et modele")
        else:
            st.info("Figure non generee. Executer le notebook 3.1-model-comparison pour la generer.")

    elif sub_tab == "Amelioration cas difficiles":
        st.subheader("Strategies d'amelioration sur les 5 categories difficiles")

        hard_case_figs = [
            ("29_hard_cases_heatmap.png", "image_AUROC — categories difficiles x variantes"),
            ("28_hard_cases_delta.png", "Gain par strategie vs baseline PatchCore @256"),
            ("31_ensemble_alpha_sweep.png", "Ensemble DINOv2 + EfficientAD — sweep alpha"),
        ]
        any_fig = False
        for fig_name, caption in hard_case_figs:
            fig_path = FIGURES_DIR / fig_name
            if fig_path.exists():
                st.image(str(fig_path), caption=caption)
                any_fig = True
        if not any_fig:
            st.info("Figures non generees. Executer les notebooks 4.0-ensemble et 4.1-hard-cases-analysis.")

    elif sub_tab == "Classification multi-classes":
        st.subheader("SimpleCNN vs ResNet-50 Transfer Learning")

        csv_path = MODELS_DIR / "classifier" / "classification_summary.csv"
        if csv_path.exists():
            df = pd.read_csv(str(csv_path))
            st.dataframe(df, use_container_width=True)

        classif_figs = [
            ("35_classification_f1_comparison.png", "Macro F1 par categorie"),
            ("34_classification_confusion_matrices.png", "Confusion matrices — ResNet-50"),
        ]
        any_classif_fig = False
        for fig_name, caption in classif_figs:
            fig_path = FIGURES_DIR / fig_name
            if fig_path.exists():
                st.image(str(fig_path), caption=caption)
                any_classif_fig = True
        if not any_classif_fig:
            st.info("Figures non generees. Executer le notebook 5.0-defect-classification.")

    elif sub_tab == "Robustesse RAD":
        st.subheader("PatchCore sur RAD — conditions reelles")

        csv_path = MODELS_DIR / "rad" / "rad_patchcore_results.csv"
        if not csv_path.exists():
            st.info("Resultats RAD non disponibles. Lancer : python -m src.models.eval_rad")
        if csv_path.exists():
            rad_df = pd.read_csv(str(csv_path))
            display_cols = [c for c in ["category", "image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_F1Score"]
                            if c in rad_df.columns]
            st.dataframe(rad_df[display_cols], use_container_width=True)

            mvtec_path = MODELS_DIR / "patchcore" / "patchcore_results.csv"
            if mvtec_path.exists():
                mvtec_df = pd.read_csv(str(mvtec_path))
                col1, col2, col3 = st.columns(3)
                col1.metric("MVTec AD image_AUROC", f"{mvtec_df['image_AUROC'].mean():.4f}")
                col2.metric("RAD image_AUROC", f"{rad_df['image_AUROC'].mean():.4f}")
                col3.metric("Delta", f"{rad_df['image_AUROC'].mean() - mvtec_df['image_AUROC'].mean():+.4f}")

        fig_path = FIGURES_DIR / "37_rad_vs_mvtec_comparison.png"
        if fig_path.exists():
            st.image(str(fig_path), caption="PatchCore — MVTec AD vs RAD")
        elif not csv_path.exists():
            pass  # message deja affiche ci-dessus
        else:
            st.info("Figure non generee. Executer le notebook 5.1-rad-evaluation.")


# ============================================================
# Main
# ============================================================

# Categories pre-chargees au demarrage (pour la soutenance)
PRELOAD_CATEGORIES = ["bottle", "screw", "cable"]


def preload_models():
    """Pre-charge les modeles pour les categories de demo."""
    for cat in PRELOAD_CATEGORIES:
        load_anomaly_model(cat, "PatchCore")
    for cat in CLASSIFICATION_CATEGORIES[:3]:  # cable, pill, screw
        load_classifier(cat)


def main():
    st.title("Detection d'anomalies sur pieces industrielles")
    st.caption("Projet Data Science — Adrien Megret — DataScientest / Mines Paris PSL")

    # Pre-charger les modeles au premier lancement
    if "preloaded" not in st.session_state:
        with st.spinner("Chargement des modeles de demo (premier lancement uniquement)..."):
            preload_models()
        st.session_state.preloaded = True

    tab1, tab2, tab3 = st.tabs([
        "Detection d'anomalies",
        "Classification de defaut",
        "Resultats",
    ])

    with tab1:
        tab_detection()
    with tab2:
        tab_classification()
    with tab3:
        tab_results()


if __name__ == "__main__":
    main()
