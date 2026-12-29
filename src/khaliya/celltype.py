"""Telling monocrystalline from polycrystalline cells, so an uploaded module needs no type given.

Mono cells have dark chamfered corners and a smooth surface; poly cells fill the square and show
crystal grains. Boosting on the defect features plus corner darkness and centre texture gets
almost every cell right, and a module takes the majority vote of its cells.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from khaliya.features import extract, normalise


def type_features(images: np.ndarray) -> np.ndarray:
    base = extract(images, np.zeros(len(images), dtype=bool))[:, :-1]
    x = normalise(images)
    n = x.shape[-1]
    k = max(2, n // 10)
    corners = np.sort(
        np.stack(
            [
                x[:, :k, :k].mean((1, 2)),
                x[:, :k, -k:].mean((1, 2)),
                x[:, -k:, :k].mean((1, 2)),
                x[:, -k:, -k:].mean((1, 2)),
            ],
            axis=1,
        ),
        axis=1,
    )
    centre = x[:, n // 4 : 3 * n // 4, n // 4 : 3 * n // 4]
    neighbours = (np.roll(centre, 1, 1) + np.roll(centre, -1, 1) + np.roll(centre, 1, 2) + np.roll(centre, -1, 2)) / 4
    texture = (centre - neighbours).std(axis=(1, 2))[:, None]
    return np.concatenate([base, corners, texture], axis=1)


class TypeDetector:
    def __init__(self) -> None:
        self.classifier = HistGradientBoostingClassifier(max_iter=200, random_state=0)

    def fit(self, images: np.ndarray, mono: np.ndarray) -> TypeDetector:
        self.classifier.fit(type_features(images), mono)
        return self

    def mono_share(self, images: np.ndarray) -> np.ndarray:
        return self.classifier.predict_proba(type_features(images))[:, list(self.classifier.classes_).index(True)]

    def module_is_mono(self, images: np.ndarray) -> tuple[bool, float]:
        """Majority vote of the cells, with the share of cells that voted mono."""
        votes = self.mono_share(images) >= 0.5
        share = float(votes.mean())
        return share >= 0.5, round(share, 3)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> TypeDetector:
        return joblib.load(path)
