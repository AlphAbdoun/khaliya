from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from khaliya.data import LEVELS, Cells
from khaliya.features import extract


class FeatureModel:
    """Gradient boosting over hand-made features, predicting the four defect grades."""

    def __init__(self, max_iter: int = 400, learning_rate: float = 0.05, seed: int = 0) -> None:
        self.classifier = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, cells: Cells) -> FeatureModel:
        # The middle grades are rare; weighting keeps the model from never predicting them.
        weight = compute_sample_weight("balanced", cells.level)
        self.classifier.fit(extract(cells.images, cells.mono), cells.level, sample_weight=weight)
        return self

    def proba(self, cells: Cells) -> np.ndarray:
        out = np.zeros((len(cells), LEVELS))
        out[:, self.classifier.classes_] = self.classifier.predict_proba(extract(cells.images, cells.mono))
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> FeatureModel:
        return joblib.load(path)
