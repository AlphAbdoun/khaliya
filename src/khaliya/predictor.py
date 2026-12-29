"""Scoring cells and whole modules with the trained models."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from khaliya.blend import Blend
from khaliya.celltype import TypeDetector
from khaliya.data import DEFECTIVE_FROM, LEVELS, Cells, resize
from khaliya.heatmap import grid, overlay
from khaliya.metrics import expected
from khaliya.module import LAYOUTS, crop, split

GRADES = ("0", "1/3", "2/3", "1")
FLAG_AT = 0.5


def guess_layout(height: int, width: int) -> tuple[int, int]:
    """The usual layout whose shape is closest to the image's, in either orientation."""
    shapes = {s for r, c in LAYOUTS.values() for s in ((r, c), (c, r))}
    return min(shapes, key=lambda rc: abs(np.log((rc[1] / rc[0]) / (width / height))))


def encode(image: Image.Image | np.ndarray, kind: str) -> bytes:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    buffer = io.BytesIO()
    if kind == "JPEG":
        image.convert("RGB").save(buffer, format="JPEG", quality=88)
    else:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def png(image: Image.Image | np.ndarray) -> str:
    return base64.b64encode(encode(image, "PNG")).decode()


def jpeg(image: Image.Image | np.ndarray) -> str:
    return base64.b64encode(encode(image, "JPEG")).decode()


@dataclass
class CellScore:
    index: int
    probability: float
    defect_chance: float
    grades: list[float]
    grade: str
    flagged: bool
    row: int | None = None
    col: int | None = None
    box: tuple[int, int, int, int] | None = None
    heatmap: list[list[float]] | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class ModuleScore:
    rows: int
    cols: int
    mono: bool
    type_given: bool
    mono_share: float | None
    cells: list[CellScore] = field(default_factory=list)
    overlay: str | None = None

    def summary(self) -> dict:
        flagged = [c for c in self.cells if c.flagged]
        worst = sorted(self.cells, key=lambda c: -c.probability)[:5]
        return {
            "cells": len(self.cells),
            "flagged": len(flagged),
            "flagged_share": round(len(flagged) / max(1, len(self.cells)), 4),
            "mean_probability": round(float(np.mean([c.probability for c in self.cells])), 4),
            "worst": [{"row": c.row, "col": c.col, "probability": c.probability} for c in worst],
        }

    def as_dict(self) -> dict:
        body = {
            "rows": self.rows,
            "cols": self.cols,
            "type": "mono" if self.mono else "poly",
            "type_given": self.type_given,
            "summary": self.summary(),
            "cells": [c.as_dict() for c in self.cells],
        }
        if self.mono_share is not None:
            body["mono_share"] = self.mono_share
        if self.overlay:
            body["overlay"] = self.overlay
        return body


class Predictor:
    def __init__(self, blend: Blend, detector: TypeDetector, size: int = 128) -> None:
        self.blend = blend
        self.detector = detector
        self.size = size

    @classmethod
    def load(cls, folder: Path) -> Predictor:
        folder = Path(folder)
        return cls(Blend.load(folder), TypeDetector.load(folder / "celltype.joblib"))

    def _cells(self, images: np.ndarray, mono: bool) -> Cells:
        small = resize(images, self.size)
        n = len(small)
        return Cells(small, np.zeros(n, dtype=np.int64), np.full(n, mono), np.zeros(n, dtype=np.int64))

    def score(
        self, images: np.ndarray, mono: bool | None = None, heatmaps: bool = False
    ) -> tuple[list[CellScore], bool, float | None, np.ndarray | None]:
        """Scores for cells cut from one module, all of one type; the type is detected when not given.
        Also returns the heat maps at model resolution when asked for."""
        share = None
        if mono is None:
            mono, share = self.detector.module_is_mono(resize(images, self.size))
        cells = self._cells(images, mono)
        if heatmaps:
            proba, maps = self.blend.proba_and_evidence(cells)
        else:
            proba, maps = self.blend.proba(cells), None
        score = expected(proba)
        out = []
        for i in range(len(images)):
            heat = grid(maps[i], weight=float(score[i])) if maps is not None else None
            out.append(
                CellScore(
                    index=i,
                    probability=round(float(score[i]), 4),
                    defect_chance=round(float(proba[i, DEFECTIVE_FROM:].sum()), 4),
                    grades=[round(float(p), 4) for p in proba[i]],
                    grade=GRADES[int(proba[i].argmax())],
                    flagged=bool(score[i] >= FLAG_AT),
                    heatmap=heat,
                )
            )
        return out, mono, share, maps

    def module(
        self,
        image: np.ndarray,
        rows: int | None = None,
        cols: int | None = None,
        mono: bool | None = None,
        heatmaps: bool = False,
        picture: bool = False,
    ) -> ModuleScore:
        """Scores for every cell of a module image. Heat maps come as a 16 by 16 grid per cell; the
        picture, the module with the maps drawn over it, is made only when asked for."""
        if rows is None or cols is None:
            rows, cols = guess_layout(*image.shape)
        cuts = split(image, rows, cols)
        cells = crop(image, cuts, 300)
        scores, is_mono, share, maps = self.score(cells, mono, heatmaps or picture)
        for cut, s in zip(cuts, scores, strict=True):
            s.row, s.col, s.box = cut.row, cut.col, cut.box
        result = ModuleScore(rows, cols, is_mono, mono is not None, share, scores)
        if picture and maps is not None:
            weights = [c.probability for c in scores]
            result.overlay = jpeg(module_overlay(image, cuts, cells, maps, weights))
        if not heatmaps:
            for s in scores:
                s.heatmap = None
        return result


def module_overlay(image: np.ndarray, cuts, cells: np.ndarray, maps: np.ndarray, weights) -> Image.Image:
    """The module with every cell tinted by its heat map, strongest on the cells most likely defective."""
    canvas = Image.fromarray(image).convert("RGB")
    for cut, cell, heat, weight in zip(cuts, cells, maps, weights, strict=True):
        x0, y0, x1, y1 = cut.box
        evidence = np.asarray(Image.fromarray(heat.astype(np.float32)).resize(cell.shape[::-1]))
        tile = overlay(cell, evidence, weight=weight).resize((x1 - x0, y1 - y0))
        canvas.paste(tile, (x0, y0))
    return canvas


def grade_columns() -> list[str]:
    return [f"p_{g.replace('/', '_')}" for g in GRADES][:LEVELS]
