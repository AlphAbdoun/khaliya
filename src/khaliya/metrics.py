from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from khaliya.data import DEFECTIVE_FROM, LEVELS


def expected(proba: np.ndarray) -> np.ndarray:
    """Defect probability as the expectation over the four grades."""
    return proba @ (np.arange(LEVELS) / (LEVELS - 1))


def calibration_error(proba: np.ndarray, level: np.ndarray, bins: int = 10) -> float:
    """Gap between the stated chance of a defect and how often cells at that chance are defective,
    averaged over equal-width bins weighted by their size."""
    stated = proba[:, DEFECTIVE_FROM:].sum(axis=1)
    truth = (level >= DEFECTIVE_FROM).astype(float)
    which = np.minimum((stated * bins).astype(int), bins - 1)
    gap = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            gap += mask.mean() * abs(stated[mask].mean() - truth[mask].mean())
    return float(gap)


def report(level: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    predicted = proba.argmax(axis=1)
    score = expected(proba)
    truth = level >= DEFECTIVE_FROM
    flagged = score >= threshold
    out = {
        "cells": int(len(level)),
        "accuracy": round(float((predicted == level).mean()), 4),
        "macro_f1": round(float(f1_score(level, predicted, average="macro", labels=range(LEVELS))), 4),
        "defect_f1": round(float(f1_score(truth, flagged, zero_division=0)), 4),
        "defect_recall": round(float(flagged[truth].mean()) if truth.any() else 0.0, 4),
        "defect_precision": round(float(truth[flagged].mean()) if flagged.any() else 0.0, 4),
        "mae": round(float(np.abs(score - level / (LEVELS - 1)).mean()), 4),
        "calibration_error": round(calibration_error(proba, level), 4),
    }
    if 0 < truth.sum() < len(truth):
        out["auc"] = round(float(roc_auc_score(truth, score)), 4)
    return out
