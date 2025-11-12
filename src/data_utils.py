from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .feature_extraction import batch_extract_lbp

logger = logging.getLogger(__name__)


def load_fer2013(csv_path: Path, usage: str = "Training") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load images and labels from the FER2013 dataset.

    Parameters
    ----------
    csv_path : Path
        Path to the FER2013 CSV file.
    usage : str
        Subset of the dataset to load (`Training`, `PublicTest`, or `PrivateTest`).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Images shaped (N, 48, 48) and labels shaped (N,).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"FER2013 file not found at {csv_path}")

    df = pd.read_csv(csv_path)
    df = df[df["Usage"] == usage]
    if df.empty:
        raise ValueError(f"No samples found for usage='{usage}' in {csv_path}")

    pixels = df["pixels"].str.split().tolist()
    images = np.array(pixels, dtype=np.uint8).reshape(-1, *config.FACE_IMAGE_SIZE)
    labels = df["emotion"].to_numpy(dtype=np.int64)

    return images, labels


def load_custom_dataset(root_dir: Path) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load a custom dataset organized by class folders.

    Parameters
    ----------
    root_dir : Path
        Path to the dataset root containing subdirectories per emotion label.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, list[str]]
        Images (N, H, W), labels (N,), and a list of class names in index order.
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Custom dataset directory not found: {root_dir}")

    image_paths: list[Tuple[Path, int]] = []
    class_names = sorted([p.name for p in root_dir.iterdir() if p.is_dir()])
    if not class_names:
        raise ValueError(f"No class subdirectories found in {root_dir}")

    for idx, class_name in enumerate(class_names):
        class_dir = root_dir / class_name
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            for image_path in class_dir.glob(ext):
                image_paths.append((image_path, idx))

    if not image_paths:
        raise ValueError(f"No images found in {root_dir}")

    images: list[np.ndarray] = []
    labels: list[int] = []
    for path, label in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            logger.warning("Skipping unreadable image: %s", path)
            continue
        resized = cv2.resize(image, config.FACE_IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        images.append(resized)
        labels.append(label)

    if not images:
        raise ValueError("All images failed to load; check your dataset integrity.")

    return np.stack(images), np.array(labels, dtype=np.int64), class_names


def prepare_features(images: np.ndarray) -> np.ndarray:
    """
    Extract LBP feature vectors from grayscale images.

    Parameters
    ----------
    images : np.ndarray
        Array shaped (N, H, W).

    Returns
    -------
    np.ndarray
        Feature matrix shaped (N, F).
    """
    return batch_extract_lbp(images)


def split_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split features and labels into training and validation subsets.
    """
    return train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

