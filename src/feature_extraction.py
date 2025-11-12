from __future__ import annotations

import numpy as np
from skimage.feature import local_binary_pattern

from . import config


def compute_lbp(image: np.ndarray) -> np.ndarray:
    """
    Compute Local Binary Pattern features for a single grayscale image.

    Parameters
    ----------
    image : np.ndarray
        2D array representing the grayscale face image.

    Returns
    -------
    np.ndarray
        1D normalized histogram of LBP codes.
    """
    lbp_image = local_binary_pattern(
        image,
        P=config.LBP_POINTS,
        R=config.LBP_RADIUS,
        method="uniform",
    )
    n_bins = config.LBP_POINTS + 2  # per scikit-image uniform pattern definition

    # Divide the image into grids and concatenate histograms for spatial info
    grid_x = config.LBP_GRID_X
    grid_y = config.LBP_GRID_Y
    height, width = image.shape
    cell_height = height // grid_y
    cell_width = width // grid_x

    histograms = []
    for y in range(grid_y):
        for x in range(grid_x):
            y_start = y * cell_height
            x_start = x * cell_width
            y_end = height if y == grid_y - 1 else (y + 1) * cell_height
            x_end = width if x == grid_x - 1 else (x + 1) * cell_width

            cell = lbp_image[y_start:y_end, x_start:x_end].ravel()
            hist, _ = np.histogram(cell, bins=np.arange(n_bins + 1), density=True)
            histograms.append(hist)

    feature_vector = np.concatenate(histograms)
    return feature_vector.astype(np.float32)


def batch_extract_lbp(images: np.ndarray) -> np.ndarray:
    """
    Compute LBP features for a batch of grayscale images.

    Parameters
    ----------
    images : np.ndarray
        Array of shape (N, H, W) with grayscale images.

    Returns
    -------
    np.ndarray
        Array of shape (N, F) where F is the length of the feature vector.
    """
    features = [compute_lbp(image) for image in images]
    return np.stack(features, axis=0)

