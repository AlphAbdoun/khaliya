"""Drawing heat maps over cells."""

from __future__ import annotations

import numpy as np
from PIL import Image


def overlay(image: np.ndarray, evidence: np.ndarray, strength: float = 0.65) -> Image.Image:
    """The cell in grey with defect evidence in red.

    Evidence is measured above the cell's own median, so a uniformly suspicious cell is not painted
    red all over, and negative evidence (the network seeing a healthy area) is left out. The squared
    scale keeps the colour on the strongest areas."""
    grey = image.astype(np.float32)
    grey = (grey - grey.min()) / max(float(np.ptp(grey)), 1.0)
    positive = np.clip(evidence - max(float(np.median(evidence)), 0.0), 0, None)
    peak = float(positive.max())
    heat = (positive / peak) ** 2 if peak > 0 else positive
    alpha = (strength * heat)[..., None]
    base = np.repeat(grey[..., None], 3, axis=2)
    red = np.array([0.93, 0.16, 0.12], dtype=np.float32)
    rgb = base * (1 - alpha) + red * alpha
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
