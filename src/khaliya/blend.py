"""The network ensemble and the feature model together.

The weight was chosen on out-of-fold scores of the 35 training modules: a quarter for the feature
model gave the best defect F1 and calibration there. The heat map comes from the networks alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from khaliya.data import Cells
from khaliya.ensemble import FoldEnsemble
from khaliya.model import FeatureModel

FEATURE_WEIGHT = 0.25


@dataclass
class Blend:
    network: FoldEnsemble
    features: FeatureModel
    weight: float = FEATURE_WEIGHT

    def proba(self, cells: Cells) -> np.ndarray:
        return self.weight * self.features.proba(cells) + (1 - self.weight) * self.network.proba(cells)

    def evidence(self, cells: Cells) -> np.ndarray:
        return self.network.evidence(cells)

    def proba_and_evidence(self, cells: Cells) -> tuple[np.ndarray, np.ndarray]:
        network, maps = self.network.proba_and_evidence(cells)
        return self.weight * self.features.proba(cells) + (1 - self.weight) * network, maps

    @classmethod
    def load(cls, folder: Path, weight: float = FEATURE_WEIGHT) -> Blend:
        return cls(FoldEnsemble.load(folder / "ensemble"), FeatureModel.load(folder / "features.joblib"), weight)
