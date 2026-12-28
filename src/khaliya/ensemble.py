"""Five networks, one per cross-validation fold, averaged.

Each member is scored on the modules it did not train on. Those out-of-fold scores give an honest
estimate on all 35 training modules, and they are what the temperature and the flagging threshold
are fitted to, so nothing is tuned on the test modules.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from khaliya.cnn import CellNet, TrainConfig, to_proba
from khaliya.data import DEFECTIVE_FROM, LEVELS, Cells
from khaliya.metrics import expected


def fit_temperature(raw: torch.Tensor, level: np.ndarray, ordinal: bool) -> float:
    target = torch.tensor(level)
    best, best_nll = 1.0, np.inf
    for t in np.exp(np.linspace(np.log(0.25), np.log(4.0), 81)):
        p = to_proba(raw, ordinal, float(t)).clamp_min(1e-7)
        nll = float(-torch.log(p[torch.arange(len(target)), target]).mean())
        if nll < best_nll:
            best, best_nll = float(t), nll
    return best


def best_threshold(score: np.ndarray, defective: np.ndarray) -> float:
    """Flagging threshold with the highest F1 on out-of-fold scores."""
    best, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 81):
        flagged = score >= t
        tp = (flagged & defective).sum()
        f1 = 2 * tp / max(1, flagged.sum() + defective.sum())
        if f1 > best_f1:
            best, best_f1 = float(t), float(f1)
    return round(best, 3)


class FoldEnsemble:
    def __init__(self, config: TrainConfig | None = None, folds: int = 5, seed: int = 0) -> None:
        self.config = config or TrainConfig(arch="residual", head="ordinal", tta=True)
        self.folds = folds
        self.seed = seed
        self.members: list[CellNet] = []
        self.temperature = 1.0
        self.threshold = 0.5
        self.oof: np.ndarray | None = None

    def fit(self, cells: Cells, folder: Path | None = None) -> FoldEnsemble:
        splitter = StratifiedGroupKFold(n_splits=self.folds, shuffle=True, random_state=self.seed)
        raw = torch.zeros(len(cells), LEVELS - 1 if self.config.head == "ordinal" else LEVELS)
        for i, (train_idx, val_idx) in enumerate(splitter.split(cells.images, cells.level, cells.module)):
            member_dir = folder / f"fold_{i}" if folder else None
            if member_dir and (member_dir / "weights.pt").exists():
                member = CellNet.load(member_dir)
            else:
                mask = np.zeros(len(cells), dtype=bool)
                mask[train_idx] = True
                member = CellNet(TrainConfig(**{**asdict(self.config), "seed": self.config.seed + i}))
                member.fit(cells.subset(mask))
                if member_dir:
                    member.save(member_dir)
            raw[val_idx] = member.raw(cells.subset(np.isin(np.arange(len(cells)), val_idx)))
            self.members.append(member)
        ordinal = self.config.head == "ordinal"
        self.temperature = fit_temperature(raw, cells.level, ordinal)
        for member in self.members:
            member.temperature = self.temperature
        self.oof = to_proba(raw, ordinal, self.temperature).numpy().astype(np.float64)
        self.threshold = best_threshold(expected(self.oof), cells.level >= DEFECTIVE_FROM)
        if folder:
            self.save(folder)
        return self

    def proba(self, cells: Cells) -> np.ndarray:
        return np.mean([m.proba(cells) for m in self.members], axis=0)

    def evidence(self, cells: Cells) -> np.ndarray:
        return np.mean([m.evidence(cells) for m in self.members], axis=0)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for i, member in enumerate(self.members):
            member.save(folder / f"fold_{i}")
        meta = {
            "config": asdict(self.config),
            "folds": self.folds,
            "seed": self.seed,
            "temperature": self.temperature,
            "threshold": self.threshold,
        }
        (folder / "ensemble.json").write_text(json.dumps(meta, indent=2) + "\n")
        if self.oof is not None:
            np.save(folder / "oof.npy", self.oof)

    @classmethod
    def load(cls, folder: Path) -> FoldEnsemble:
        meta = json.loads((folder / "ensemble.json").read_text())
        model = cls(TrainConfig(**meta["config"]), meta["folds"], meta["seed"])
        model.members = [CellNet.load(folder / f"fold_{i}") for i in range(meta["folds"])]
        model.temperature = meta["temperature"]
        model.threshold = meta["threshold"]
        if (folder / "oof.npy").exists():
            model.oof = np.load(folder / "oof.npy")
        return model
