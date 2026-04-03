"""
Pipeline de preprocessing pour MVTec AD.
Resize, conversion RGB, normalisation, augmentation.
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


# Statistiques ImageNet (standard pour les backbones pré-entraînés)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Catégories MVTec AD
TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
ALL_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper"
]


def get_transform(image_size=256, augment=False):
    """Retourne le pipeline de transformations.

    Args:
        image_size: Taille cible (carré).
        augment: Si True, ajoute des augmentations légères (train uniquement).
    """
    t = []
    t.append(transforms.Resize((image_size, image_size)))

    if augment:
        t.append(transforms.RandomHorizontalFlip(p=0.5))
        t.append(transforms.RandomVerticalFlip(p=0.5))
        t.append(transforms.RandomRotation(degrees=5))
        t.append(transforms.ColorJitter(brightness=0.05, contrast=0.05))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(t)


def get_mask_transform(image_size=256):
    """Transformations pour les masques ground truth (pas de normalisation)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
    ])


class MVTecDataset(Dataset):
    """Dataset PyTorch pour MVTec AD.

    Args:
        data_dir: Chemin vers data/raw/
        category: Catégorie MVTec (ex: "bottle")
        split: "train" ou "test"
        image_size: Taille de resize
        augment: Augmentation (train uniquement)
    """

    def __init__(self, data_dir, category, split="train", image_size=256, augment=False):
        self.data_dir = Path(data_dir)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.transform = get_transform(image_size, augment=(augment and split == "train"))
        self.mask_transform = get_mask_transform(image_size)

        self.image_paths = []
        self.mask_paths = []
        self.labels = []       # 0 = normal, 1 = anomal
        self.defect_types = []

        self._load_paths()

    def _load_paths(self):
        split_dir = self.data_dir / self.category / self.split
        for defect_type in sorted(os.listdir(split_dir)):
            defect_dir = split_dir / defect_type
            if not defect_dir.is_dir():
                continue

            is_good = (defect_type == "good")

            for img_path in sorted(defect_dir.glob("*.png")):
                self.image_paths.append(img_path)
                self.labels.append(0 if is_good else 1)
                self.defect_types.append(defect_type)

                if not is_good and self.split == "test":
                    mask_path = (self.data_dir / self.category / "ground_truth"
                                 / defect_type / (img_path.stem + "_mask.png"))
                    self.mask_paths.append(mask_path if mask_path.exists() else None)
                else:
                    self.mask_paths.append(None)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)

        label = self.labels[idx]

        if self.mask_paths[idx] is not None:
            mask = Image.open(self.mask_paths[idx]).convert("L")
            mask = self.mask_transform(mask)
            mask = (mask > 0.5).float()
        else:
            mask = torch.zeros(1, self.image_size, self.image_size)

        return {
            "image": img,
            "label": label,
            "mask": mask,
            "defect_type": self.defect_types[idx],
            "path": str(self.image_paths[idx])
        }


class DefectClassificationDataset(Dataset):
    """Dataset pour la classification multi-classes des types de défauts.

    Charge uniquement les images anomales du test set (exclut "good").
    Retourne (image_tensor, label_int).

    Args:
        data_dir: Chemin vers data/raw/
        category: Catégorie MVTec (ex: "cable")
        image_size: Taille de resize
        augment: Augmentation
        indices: Sous-ensemble d'indices (pour split train/val)
    """

    def __init__(self, data_dir, category, image_size=224, augment=False, indices=None):
        self.data_dir = Path(data_dir)
        self.category = category
        self.image_size = image_size
        self.transform = get_transform(image_size, augment=augment)

        self.image_paths = []
        self.class_labels = []  # int labels
        self.class_to_idx = {}
        self.idx_to_class = {}

        self._load_paths()

        # Sous-ensemble si indices fournis
        if indices is not None:
            self.image_paths = [self.image_paths[i] for i in indices]
            self.class_labels = [self.class_labels[i] for i in indices]

    def _load_paths(self):
        test_dir = self.data_dir / self.category / "test"
        defect_types = sorted([
            d.name for d in test_dir.iterdir()
            if d.is_dir() and d.name != "good"
        ])

        self.class_to_idx = {name: idx for idx, name in enumerate(defect_types)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        for defect_type in defect_types:
            defect_dir = test_dir / defect_type
            for img_path in sorted(defect_dir.glob("*.png")):
                self.image_paths.append(img_path)
                self.class_labels.append(self.class_to_idx[defect_type])

    @property
    def num_classes(self):
        return len(self.class_to_idx)

    def get_class_weights(self):
        """Retourne les poids inverses des classes pour CrossEntropyLoss."""
        labels = np.array(self.class_labels)
        counts = np.bincount(labels, minlength=self.num_classes).astype(float)
        counts[counts == 0] = 1.0
        weights = 1.0 / counts
        weights = weights / weights.sum() * self.num_classes
        return torch.FloatTensor(weights)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)
        label = self.class_labels[idx]
        return img, label


def compute_dataset_stats(data_dir, category, image_size=256, max_images=100):
    """Calcule moyenne et écart-type par canal sur le train set (avant normalisation ImageNet).

    Utile pour vérifier la cohérence des données ou pour une normalisation custom.
    """
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    train_dir = Path(data_dir) / category / "train" / "good"
    imgs = sorted(train_dir.glob("*.png"))[:max_images]

    pixel_sum = torch.zeros(3)
    pixel_sq_sum = torch.zeros(3)
    n_pixels = 0

    for img_path in imgs:
        img = Image.open(img_path).convert("RGB")
        tensor = transform(img)  # (3, H, W)
        pixel_sum += tensor.sum(dim=[1, 2])
        pixel_sq_sum += (tensor ** 2).sum(dim=[1, 2])
        n_pixels += tensor.shape[1] * tensor.shape[2]

    mean = pixel_sum / n_pixels
    std = torch.sqrt(pixel_sq_sum / n_pixels - mean ** 2)
    return mean.tolist(), std.tolist()
