"""Heat maps: how strongly the networks see a defect at each point of a cell."""

from __future__ import annotations

import numpy as np
from PIL import Image

RED = np.array([0.93, 0.16, 0.12], dtype=np.float32)


def intensity(evidence: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """Evidence as a 0 to 1 map.

    Evidence is measured above the cell's own median, so a uniformly suspicious cell is not marked
    all over, and negative evidence (the network seeing a healthy area) is left out. The squared
    scale keeps the mark on the strongest areas. The weight, usually the cell's defect probability,
    fades the map on cells the model considers healthy, whose strongest area means little."""
    positive = np.clip(evidence - max(float(np.median(evidence)), 0.0), 0, None)
    peak = float(positive.max())
    heat = (positive / peak) ** 2 if peak > 0 else positive
    return heat * min(max(weight, 0.0), 1.0)


def grid(evidence: np.ndarray, weight: float = 1.0, size: int = 16) -> list[list[float]]:
    """The intensity on a coarse square grid, small enough to send for every cell of a module."""
    heat = intensity(evidence, weight).astype(np.float32)
    small = np.asarray(Image.fromarray(heat).resize((size, size), Image.Resampling.BOX))
    return np.round(small, 3).tolist()


def overlay(image: np.ndarray, evidence: np.ndarray, strength: float = 0.65, weight: float = 1.0) -> Image.Image:
    """The cell in grey with its heat map in red."""
    grey = image.astype(np.float32)
    grey = (grey - grey.min()) / max(float(np.ptp(grey)), 1.0)
    alpha = (strength * intensity(evidence, weight))[..., None]
    base = np.repeat(grey[..., None], 3, axis=2)
    rgb = base * (1 - alpha) + RED * alpha
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
