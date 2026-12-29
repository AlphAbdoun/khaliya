"""Test modules of the dataset rebuilt as whole module images, to try the service on.

Only the nine held-out modules are offered, so a sample is never one the models trained on.
The cells are laid out in the dataset's order, as their places in the module are not recorded.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from khaliya.module import layout, mosaic


@lru_cache(maxsize=1)
def _dataset():
    try:
        from elpv_dataset.utils import load_dataset
    except ImportError:
        return None
    return load_dataset(return_module_ids=True)


def available() -> list[dict]:
    data = _dataset()
    if data is None:
        return []
    from khaliya.data import Cells, test_modules

    _, probability, types, module = data
    level = np.rint(probability * 3).astype(np.int64)
    cells = Cells(np.empty((len(module), 0, 0), dtype=np.uint8), level, types == "mono", module)
    out = []
    for m in test_modules(cells):
        mask = module == m
        rows, cols = layout(int(mask.sum()))
        out.append(
            {
                "module": int(m),
                "type": str(types[mask][0]),
                "cells": int(mask.sum()),
                "rows": rows,
                "cols": cols,
                "defective": int((probability[mask] >= 0.5).sum()),
            }
        )
    return out


def image(module: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The module image and the experts' defect probability of each cell, in layout order."""
    data = _dataset()
    if data is None or module not in {s["module"] for s in available()}:
        return None
    images, probability, _, ids = data
    mask = ids == module
    return mosaic(images[mask]), probability[mask]
