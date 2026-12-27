from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from khaliya.data import DEFECTIVE_FROM, LEVELS


def expected(proba: np.ndarray) -> np.ndarray:
    """Defect probability as the expectation over the four grades."""
    return proba @ (np.arange(LEVELS) / (LEVELS - 1))


def report(level: np.ndarray, proba: np.ndarray) -> dict:
    predicted = proba.argmax(axis=1)
    score = expected(proba)
    truth = level >= DEFECTIVE_FROM
    flagged = score >= 0.5
    out = {
        "cells": int(len(level)),
        "accuracy": round(float((predicted == level).mean()), 4),
        "macro_f1": round(float(f1_score(level, predicted, average="macro", labels=range(LEVELS))), 4),
        "defect_f1": round(float(f1_score(truth, flagged, zero_division=0)), 4),
        "defect_recall": round(float(flagged[truth].mean()) if truth.any() else 0.0, 4),
        "defect_precision": round(float(truth[flagged].mean()) if flagged.any() else 0.0, 4),
        "mae": round(float(np.abs(score - level / (LEVELS - 1)).mean()), 4),
    }
    if 0 < truth.sum() < len(truth):
        out["auc"] = round(float(roc_auc_score(truth, score)), 4)
    return out
