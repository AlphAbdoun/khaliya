from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from khaliya.data import LEVELS, Cells, split, test_modules
from khaliya.metrics import report


def cross_validate(make, cells: Cells, folds: int = 5, seed: int = 0) -> tuple[dict, np.ndarray]:
    """Whole modules held out in each fold, stratified so every fold sees all four grades."""
    out = np.zeros((len(cells), LEVELS))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, val_idx in splitter.split(cells.images, cells.level, cells.module):
        mask = np.zeros(len(cells), dtype=bool)
        mask[train_idx] = True
        model = make().fit(cells.subset(mask))
        out[val_idx] = model.proba(cells.subset(~mask))
    return report(cells.level, out), out


def by_type(cells: Cells, proba: np.ndarray) -> dict:
    return {name: report(cells.level[m], proba[m]) for name, m in (("mono", cells.mono), ("poly", ~cells.mono))}


def evaluate(make, cells: Cells, *, cv: bool = True, folds: int = 5) -> tuple[dict, object]:
    started = time.time()
    train, test = split(cells)
    record: dict = {
        "test_modules": test_modules(cells).tolist(),
        "train_cells": len(train),
        "test_cells": len(test),
    }
    if cv:
        record["cv"], _ = cross_validate(make, train, folds)
    model = make().fit(train)
    proba = model.proba(test)
    record["test"] = report(test.level, proba)
    record["test_by_type"] = by_type(test, proba)
    record["seconds"] = round(time.time() - started, 1)
    record["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    return record, model


def save(record: dict, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stamp = record["finished"].replace(":", "").replace("-", "")
    path = folder / f"{stamp}_{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def run_ensemble(cells: Cells, args) -> dict:
    from khaliya.cnn import TrainConfig
    from khaliya.ensemble import FoldEnsemble

    started = time.time()
    train, test = split(cells)
    config = TrainConfig(epochs=args.epochs, width=args.width, arch="residual", head=args.head, tta=True)
    model = FoldEnsemble(config, folds=args.folds).fit(train, args.save_model)
    proba = model.proba(test)
    return {
        "model": f"ensemble_{args.head}",
        "test_modules": test_modules(cells).tolist(),
        "calibration": model.calibrator.state(),
        "threshold": model.threshold,
        "cv": report(train.level, model.oof),
        "cv_at_threshold": report(train.level, model.oof, model.threshold),
        "test": report(test.level, proba),
        "test_at_threshold": report(test.level, proba, model.threshold),
        "test_by_type": by_type(test, proba),
        "seconds": round(time.time() - started, 1),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def run_modules(predictor, originals: Cells, small: Cells) -> dict:
    """Each test module rebuilt as one image from its full-size cells, cut apart again and scored.

    The cells are laid out in the dataset's order, as their places in the module are not recorded.
    The comparison with scoring the cells directly checks that cutting loses nothing."""
    from khaliya.module import layout, mosaic

    started = time.time()
    held = test_modules(originals)
    rows_out, all_level, all_proba, direct = [], [], [], []
    for m in held:
        mask = originals.module == m
        cells = originals.subset(mask)
        rows, cols = layout(len(cells))
        image = mosaic(cells.images, rows, cols)
        result = predictor.module(image)
        proba = np.array([c.grades for c in result.cells])
        reference = predictor.blend.proba(small.subset(small.module == m))
        all_level.append(cells.level)
        all_proba.append(proba)
        direct.append(reference)
        rows_out.append(
            {
                "module": int(m),
                "type": "mono" if cells.mono[0] else "poly",
                "type_detected": "mono" if result.mono else "poly",
                "layout_guessed": [result.rows, result.cols],
                "layout": [rows, cols],
                "cells": len(cells),
                "defective": int(cells.defective.sum()),
                "flagged": result.summary()["flagged"],
                "max_gap_to_direct": round(float(np.abs(proba - reference).max()), 4),
                **{k: v for k, v in report(cells.level, proba).items() if k in ("defect_f1", "auc")},
            }
        )
    level, proba = np.concatenate(all_level), np.concatenate(all_proba)
    return {
        "modules": rows_out,
        "all": report(level, proba),
        "direct": report(level, np.concatenate(direct)),
        "seconds": round(time.time() - started, 1),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
