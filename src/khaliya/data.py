"""The ELPV dataset: 2,624 cells from 44 modules, each with a defect probability graded by experts.

The grades are 0, 1/3, 2/3 and 1, kept here as levels 0 to 3. A cell counts as defective
from level 2 up, as in the dataset's own benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

LEVELS = 4
DEFECTIVE_FROM = 2
TEST_SHARE = 0.2


@dataclass
class Cells:
    images: np.ndarray  # (n, size, size) uint8
    level: np.ndarray  # (n,) int, 0 to 3
    mono: np.ndarray  # (n,) bool
    module: np.ndarray  # (n,) int

    def __len__(self) -> int:
        return len(self.level)

    def subset(self, mask: np.ndarray) -> Cells:
        return Cells(self.images[mask], self.level[mask], self.mono[mask], self.module[mask])

    @property
    def probability(self) -> np.ndarray:
        return self.level / (LEVELS - 1)

    @property
    def defective(self) -> np.ndarray:
        return self.level >= DEFECTIVE_FROM


def resize(images: np.ndarray, size: int) -> np.ndarray:
    if images.shape[-1] == size:
        return images
    return np.stack([np.asarray(Image.fromarray(im).resize((size, size), Image.Resampling.BILINEAR)) for im in images])


def load(size: int = 128, cache: Path | None = None) -> Cells:
    """All cells at size x size pixels, cached as one compressed file when a folder is given."""
    path = cache / f"elpv_{size}.npz" if cache else None
    if path and path.exists():
        with np.load(path) as f:
            return Cells(f["images"], f["level"], f["mono"], f["module"])
    from elpv_dataset.utils import load_dataset

    images, probability, types, module = load_dataset(return_module_ids=True)
    cells = Cells(
        resize(images, size),
        np.rint(probability * (LEVELS - 1)).astype(np.int64),
        types == "mono",
        module.astype(np.int64),
    )
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, images=cells.images, level=cells.level, mono=cells.mono, module=cells.module)
    return cells


def test_modules(cells: Cells, share: float = TEST_SHARE) -> np.ndarray:
    """Modules held out for the final test: every fifth module after sorting by type and defect rate,
    so the test set spans mono and poly modules from nearly flawless to badly damaged."""
    ids = np.unique(cells.module)
    rate = np.array([cells.defective[cells.module == m].mean() for m in ids])
    mono = np.array([cells.mono[cells.module == m].mean() > 0.5 for m in ids])
    order = ids[np.lexsort((rate, mono))]
    step = round(1 / share)
    return np.sort(order[step // 2 :: step])


def split(cells: Cells) -> tuple[Cells, Cells]:
    held = np.isin(cells.module, test_modules(cells))
    return cells.subset(~held), cells.subset(held)
