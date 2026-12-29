"""Whole modules: cutting a module image into cells, and putting cells back together.

An EL module image, cropped and viewed front-on as EL cameras deliver it after correction, shows
its cells as bright squares separated by dark gaps. The cuts are found from the row and column
brightness profiles: for the expected number of rows and columns, every boundary is moved to the
darkest point near where an even grid would put it. Each cell is then trimmed to its bright area.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

GAP_LEVEL = 12

# Layouts of the modules in the ELPV dataset, by cell count.
LAYOUTS = {60: (6, 10), 54: (6, 9), 50: (5, 10), 72: (6, 12), 48: (6, 8)}


def layout(count: int) -> tuple[int, int]:
    if count in LAYOUTS:
        return LAYOUTS[count]
    rows = max(r for r in range(1, int(count**0.5) + 1) if count % r == 0)
    return rows, count // rows


def mosaic(cells: np.ndarray, rows: int | None = None, cols: int | None = None, gap: int = 6) -> np.ndarray:
    """Cells laid out row by row with dark gaps between them, as they sit in a module."""
    n, h, w = cells.shape
    if rows is None or cols is None:
        rows, cols = layout(n)
    out = np.full((rows * h + (rows + 1) * gap, cols * w + (cols + 1) * gap), GAP_LEVEL, dtype=np.uint8)
    for i in range(min(n, rows * cols)):
        r, c = divmod(i, cols)
        y, x = gap + r * (h + gap), gap + c * (w + gap)
        out[y : y + h, x : x + w] = cells[i]
    return out


def _smooth(profile: np.ndarray, width: int) -> np.ndarray:
    width = max(1, width | 1)
    kernel = np.ones(width) / width
    return np.convolve(np.pad(profile, width // 2, mode="edge"), kernel, mode="valid")


def _boundaries(profile: np.ndarray, count: int) -> np.ndarray:
    """Positions of the count + 1 cuts along one axis, each at the darkest point near its even spot."""
    length = len(profile)
    step = length / count
    smooth = _smooth(profile, int(step * 0.04))
    window = int(step * 0.2)
    cuts = [0]
    for k in range(1, count):
        guess = int(round(k * step))
        lo, hi = max(1, guess - window), min(length - 1, guess + window)
        cuts.append(lo + int(np.argmin(smooth[lo:hi])))
    cuts.append(length)
    return np.array(cuts)


MAX_TRIM = 0.05


def _trim(span: np.ndarray, threshold: float, outer_start: bool, outer_end: bool) -> tuple[int, int]:
    """First and last positions of a profile above the threshold: the cell without its gaps.

    Gaps between cells are thin, so at most 5 % is cut from an inner side, and a cell whose edge
    is dark from a defect keeps that edge. On the module's outer sides the margin can be wider."""
    bright = np.flatnonzero(span > threshold)
    if len(bright) == 0:
        return 0, len(span)
    inner, outer = int(len(span) * MAX_TRIM), len(span) // 3
    start = min(int(bright[0]), outer if outer_start else inner)
    end = max(int(bright[-1]) + 1, len(span) - (outer if outer_end else inner))
    return start, end


@dataclass
class Cut:
    row: int
    col: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the module image


def split(image: np.ndarray, rows: int, cols: int) -> list[Cut]:
    image = image.astype(np.float32)
    ys = _boundaries(image.mean(axis=1), rows)
    xs = _boundaries(image.mean(axis=0), cols)
    # Trim only what is about as dark as the gaps: cells have dark rims of their own, which the
    # models were trained with and must keep.
    gap, typical = np.percentile(image, [2, 50])
    level = float(gap + 0.2 * (typical - gap))
    cuts = []
    for r in range(rows):
        for c in range(cols):
            y0, y1, x0, x1 = ys[r], ys[r + 1], xs[c], xs[c + 1]
            patch = image[y0:y1, x0:x1]
            dy0, dy1 = _trim(patch.mean(axis=1), level, r == 0, r == rows - 1)
            dx0, dx1 = _trim(patch.mean(axis=0), level, c == 0, c == cols - 1)
            cuts.append(Cut(r, c, (int(x0 + dx0), int(y0 + dy0), int(x0 + dx1), int(y0 + dy1))))
    return cuts


def crop(image: np.ndarray, cuts: list[Cut], size: int) -> np.ndarray:
    out = []
    for cut in cuts:
        x0, y0, x1, y1 = cut.box
        cell = Image.fromarray(image[y0:y1, x0:x1].astype(np.uint8))
        out.append(np.asarray(cell.resize((size, size), Image.Resampling.BILINEAR)))
    return np.stack(out)


def to_grey(image: Image.Image) -> np.ndarray:
    """Any uploaded picture as an 8-bit grey array; 16-bit EL frames are scaled to their own range."""
    if image.mode in ("I;16", "I;16B", "I", "F"):
        values = np.asarray(image, dtype=np.float32)
        lo, hi = np.percentile(values, [0.5, 99.5])
        return np.clip((values - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
    return np.asarray(image.convert("L"))
