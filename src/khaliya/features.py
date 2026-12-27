"""Hand-made image features for the boosting baseline.

Electroluminescence brightness varies from module to module, so every cell is first divided by
its own median. Cracks and inactive areas then show as dark lines and dark patches whatever the
exposure. Block statistics are sorted so that the features do not depend on the cell's orientation.
"""

from __future__ import annotations

import numpy as np

GRID = 4
BANDS = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5)


def normalise(images: np.ndarray) -> np.ndarray:
    x = images.astype(np.float32)
    median = np.median(x.reshape(len(x), -1), axis=1)[:, None, None]
    return x / np.maximum(median, 1.0)


def _blocks(x: np.ndarray) -> np.ndarray:
    n, h, w = x.shape
    bh, bw = h // GRID, w // GRID
    return (
        x[:, : bh * GRID, : bw * GRID]
        .reshape(n, GRID, bh, GRID, bw)
        .transpose(0, 1, 3, 2, 4)
        .reshape(n, GRID * GRID, -1)
    )


def _radial_energy(x: np.ndarray) -> np.ndarray:
    n, h, w = x.shape
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(x - x.mean(axis=(1, 2), keepdims=True)), axes=(1, 2))) ** 2
    yy, xx = np.mgrid[:h, :w]
    radius = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)
    total = spectrum.sum(axis=(1, 2)) + 1e-9
    edges = (0.0, *BANDS)
    return np.stack(
        [
            spectrum[:, (radius >= lo) & (radius < hi)].sum(axis=1) / total
            for lo, hi in zip(edges, edges[1:], strict=False)
        ],
        axis=1,
    )


def extract(images: np.ndarray, mono: np.ndarray) -> np.ndarray:
    x = normalise(images)
    flat = x.reshape(len(x), -1)
    pct = np.percentile(flat, [1, 5, 10, 25, 75, 90, 99], axis=1).T
    dark = np.stack([(flat < t).mean(axis=1) for t in (0.3, 0.5, 0.7)], axis=1)

    blocks = _blocks(x)
    block_mean = np.sort(blocks.mean(axis=2), axis=1)
    block_std = np.sort(blocks.std(axis=2), axis=1)
    block_dark = np.sort((blocks < 0.6).mean(axis=2), axis=1)

    gy, gx = np.gradient(x, axis=(1, 2))
    grad = np.hypot(gx, gy).reshape(len(x), -1)
    # A thin dark line is a local minimum across its direction, which the Laplacian shows as a peak.
    lap = (np.roll(x, 1, 1) + np.roll(x, -1, 1) + np.roll(x, 1, 2) + np.roll(x, -1, 2) - 4 * x)[:, 2:-2, 2:-2].reshape(
        len(x), -1
    )
    edges = np.stack(
        [
            grad.mean(axis=1),
            grad.std(axis=1),
            np.percentile(grad, 95, axis=1),
            np.percentile(grad, 99, axis=1),
            np.percentile(lap, 99, axis=1),
            (lap > 0.3).mean(axis=1),
        ],
        axis=1,
    )
    rows, cols = x.mean(axis=2), x.mean(axis=1)
    profile = np.concatenate(
        [
            np.sort(np.stack([rows.min(axis=1), cols.min(axis=1)], axis=1), axis=1),
            np.sort(np.stack([rows.std(axis=1), cols.std(axis=1)], axis=1), axis=1),
        ],
        axis=1,
    )

    return np.concatenate(
        [
            flat.std(axis=1, keepdims=True),
            pct,
            dark,
            block_mean,
            block_std,
            block_dark,
            edges,
            profile,
            _radial_energy(x),
            mono[:, None].astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)
