"""Five networks, one per cross-validation fold, averaged.

Each member is scored on the modules it did not train on. Those out-of-fold scores give an honest
estimate on all 35 training modules, and they are what the calibration and the flagging threshold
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


class Calibrator:
    """Maps averaged network outputs to probabilities that match observed frequencies.

    The ordinal head is trained with class weights, which pushes every threshold toward the rare
    grades; a single temperature cannot undo that shift. So each cumulative logit gets its own slope
    and offset, fitted by logistic regression on out-of-fold outputs. The softmax head uses a temperature.
    """

    def __init__(self, ordinal: bool, slope=None, offset=None, temperature: float = 1.0) -> None:
        self.ordinal = ordinal
        self.slope = np.ones(LEVELS - 1) if slope is None else np.asarray(slope, dtype=np.float64)
        self.offset = np.zeros(LEVELS - 1) if offset is None else np.asarray(offset, dtype=np.float64)
        self.temperature = temperature

    def fit(self, raw: torch.Tensor, level: np.ndarray) -> Calibrator:
        if not self.ordinal:
            self.temperature = fit_temperature(raw, level, ordinal=False)
            return self
        from sklearn.linear_model import LogisticRegression

        x = raw.numpy().astype(np.float64)
        for k in range(LEVELS - 1):
            fit = LogisticRegression(C=100.0).fit(x[:, k : k + 1], level > k)
            self.slope[k], self.offset[k] = float(fit.coef_[0, 0]), float(fit.intercept_[0])
        return self

    def __call__(self, raw: torch.Tensor) -> np.ndarray:
        if not self.ordinal:
            return to_proba(raw, False, self.temperature).numpy().astype(np.float64)
        scaled = raw * torch.tensor(self.slope, dtype=raw.dtype) + torch.tensor(self.offset, dtype=raw.dtype)
        return to_proba(scaled, True).numpy().astype(np.float64)

    def state(self) -> dict:
        return {"slope": self.slope.tolist(), "offset": self.offset.tolist(), "temperature": self.temperature}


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
        self.calibrator = Calibrator(self.config.head == "ordinal")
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
        self.calibrator = Calibrator(self.config.head == "ordinal").fit(raw, cells.level)
        self.oof = self.calibrator(raw)
        self.threshold = best_threshold(expected(self.oof), cells.level >= DEFECTIVE_FROM)
        if folder:
            self.save(folder)
        return self

    def proba(self, cells: Cells) -> np.ndarray:
        return self.calibrator(torch.stack([m.raw(cells) for m in self.members]).mean(dim=0))

    def evidence(self, cells: Cells) -> np.ndarray:
        return self.proba_and_evidence(cells)[1]

    def proba_and_evidence(self, cells: Cells) -> tuple[np.ndarray, np.ndarray]:
        pairs = [m.raw_and_evidence(cells) for m in self.members]
        raw = torch.stack([r for r, _ in pairs]).mean(dim=0)
        return self.calibrator(raw), np.mean([e for _, e in pairs], axis=0)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for i, member in enumerate(self.members):
            member.save(folder / f"fold_{i}")
        meta = {
            "config": asdict(self.config),
            "folds": self.folds,
            "seed": self.seed,
            "calibration": self.calibrator.state(),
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
        model.calibrator = Calibrator(model.config.head == "ordinal", **meta["calibration"])
        model.threshold = meta["threshold"]
        if (folder / "oof.npy").exists():
            model.oof = np.load(folder / "oof.npy")
        return model
