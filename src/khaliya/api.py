"""HTTP service: upload a module or cell images, get defect probabilities and heat maps."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
from PIL import Image, UnidentifiedImageError

from khaliya import __version__, samples
from khaliya.module import to_grey
from khaliya.predictor import GRADES, Predictor, encode, guess_layout

MAX_BYTES = 40 * 1024 * 1024
MIN_CELL = 32
TYPES = {"auto": None, "mono": True, "poly": False}


def read_image(content: bytes) -> np.ndarray:
    if len(content) > MAX_BYTES:
        raise HTTPException(413, f"images up to {MAX_BYTES // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(content)) as image:
            return to_grey(image)
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(422, "not an image this service can read (PNG, JPEG, TIFF or BMP)") from error


def to_csv(result: dict) -> str:
    header = ["row", "col", "probability", "defect_chance", "grade", "flagged", *(f"p_{g}" for g in GRADES)]
    header += ["x0", "y0", "x1", "y1"]
    lines = [",".join(header)]
    for c in result["cells"]:
        box = c.get("box", ("", "", "", ""))
        values = [c.get("row", ""), c.get("col", ""), c["probability"], c["defect_chance"], c["grade"], c["flagged"]]
        lines.append(",".join(str(v) for v in [*values, *c["grades"], *box]))
    return "\n".join(lines) + "\n"


def create_app(predictor: Predictor, cors: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="Khaliya", version=__version__)
    if cors:
        app.add_middleware(CORSMiddleware, allow_origins=cors, allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "samples": len(samples.available())}

    @app.get("/samples")
    def sample_list() -> list[dict]:
        return samples.available()

    @app.get("/samples/{module}.png")
    def sample_image(module: int) -> Response:
        found = samples.image(module)
        if found is None:
            raise HTTPException(404, "no such test module")
        return Response(content=encode(found[0], "PNG"), media_type="image/png")

    @app.get("/samples/{module}/labels")
    def sample_labels(module: int) -> list[float]:
        found = samples.image(module)
        if found is None:
            raise HTTPException(404, "no such test module")
        return [round(float(p), 4) for p in found[1]]

    @app.post("/predict/module", response_model=None)
    async def predict_module(
        file: Annotated[UploadFile, File(description="EL image of a whole module, cropped and front-on")],
        rows: Annotated[int | None, Query(ge=1, le=40)] = None,
        cols: Annotated[int | None, Query(ge=1, le=40)] = None,
        type: Annotated[str, Query(pattern="^(auto|mono|poly)$")] = "auto",
        heatmaps: bool = True,
        picture: bool = False,
        output: Annotated[str, Query(pattern="^(json|csv)$")] = "json",
    ):
        image = read_image(await file.read(MAX_BYTES + 1))
        if (rows is None) != (cols is None):
            raise HTTPException(422, "give both rows and cols, or neither")
        if rows is None or cols is None:
            rows, cols = guess_layout(*image.shape)
        # Checked before any scoring, so a wrong layout costs nothing.
        if min(image.shape[0] / rows, image.shape[1] / cols) < MIN_CELL:
            raise HTTPException(422, f"cells would be under {MIN_CELL} pixels; check rows and cols")
        as_json = output == "json"
        result = predictor.module(image, rows, cols, TYPES[type], heatmaps and as_json, picture and as_json)
        body = result.as_dict()
        body["width"], body["height"] = int(image.shape[1]), int(image.shape[0])
        if output == "csv":
            return PlainTextResponse(to_csv(body), media_type="text/csv")
        return body

    @app.post("/predict/cells")
    async def predict_cells(
        files: Annotated[list[UploadFile], File(description="one image per cell, all from one module")],
        type: Annotated[str, Query(pattern="^(auto|mono|poly)$")] = "auto",
        heatmaps: bool = True,
    ) -> dict:
        if len(files) > 200:
            raise HTTPException(413, "up to 200 cells at a time")
        images = []
        for f in files:
            grey = read_image(await f.read(MAX_BYTES + 1))
            if min(grey.shape) < MIN_CELL:
                raise HTTPException(422, f"{f.filename}: cells must be at least {MIN_CELL} pixels")
            images.append(np.asarray(Image.fromarray(grey).resize((300, 300), Image.Resampling.BILINEAR)))
        scores, mono, share, _ = predictor.score(np.stack(images), TYPES[type], heatmaps)
        cells = []
        for f, s in zip(files, scores, strict=True):
            cells.append({"file": f.filename, **s.as_dict()})
        body = {"type": "mono" if mono else "poly", "type_given": type != "auto", "cells": cells}
        if share is not None:
            body["mono_share"] = share
        return body

    return app


def app_from_env() -> FastAPI:
    folder = Path(os.environ.get("KHALIYA_MODELS", "models"))
    origins = [o for o in os.environ.get("KHALIYA_CORS", "").split(",") if o]
    return create_app(Predictor.load(folder), cors=origins)
