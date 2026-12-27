from __future__ import annotations

import numpy as np
import pytest

from khaliya.data import Cells


def synthetic_cells(per_module: int = 20, modules: int = 10, size: int = 64, seed: int = 0) -> Cells:
    """Bright cells, some crossed by a dark crack or with a dark corner, graded by damage."""
    rng = np.random.default_rng(seed)
    n = per_module * modules
    images = np.clip(rng.normal(170, 12, (n, size, size)), 0, 255)
    level = rng.integers(0, 4, n)
    for i, grade in enumerate(level):
        if grade >= 1:
            row = rng.integers(8, size - 8)
            images[i, row - grade : row + grade, :] *= 0.3
        if grade == 3:
            images[i, : size // 3, : size // 3] *= 0.2
    images *= rng.uniform(0.6, 1.3, (n, 1, 1))
    return Cells(
        np.clip(images, 0, 255).astype(np.uint8),
        level.astype(np.int64),
        np.repeat(np.arange(modules) % 2 == 0, per_module),
        np.repeat(np.arange(1, modules + 1), per_module),
    )


@pytest.fixture
def cells() -> Cells:
    return synthetic_cells()
