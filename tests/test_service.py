import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import synthetic_cells
from khaliya.api import create_app
from khaliya.celltype import TypeDetector
from khaliya.cli import main
from khaliya.cnn import TrainConfig
from khaliya.ensemble import FoldEnsemble
from khaliya.model import FeatureModel
from khaliya.module import mosaic
from khaliya.predictor import Predictor, guess_layout


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    train = synthetic_cells(per_module=30, modules=8, size=64, seed=2)
    config = TrainConfig(epochs=8, batch=16, width=8, threads=2, arch="residual", head="ordinal")
    FoldEnsemble(config, folds=2).fit(train, folder / "ensemble")
    FeatureModel(max_iter=60).fit(train).save(folder / "features.joblib")
    TypeDetector().fit(train.images, train.mono).save(folder / "celltype.joblib")
    return folder


@pytest.fixture(scope="module")
def client(models):
    return TestClient(create_app(Predictor.load(models)))


@pytest.fixture(scope="module")
def module_png():
    cells = synthetic_cells(per_module=60, modules=1, size=64, seed=9)
    buffer = io.BytesIO()
    Image.fromarray(mosaic(cells.images, 6, 10)).save(buffer, format="PNG")
    return buffer.getvalue(), cells


def test_layout_is_guessed_from_the_image_shape():
    assert guess_layout(600, 1000) == (6, 10)
    assert guess_layout(1000, 600) == (10, 6)
    assert guess_layout(600, 1200) == (6, 12)


def test_module_scores_every_cell_with_heat_maps(client, module_png):
    content, cells = module_png
    body = client.post("/predict/module", files={"file": ("m.png", content)}).json()
    assert (body["rows"], body["cols"]) == (6, 10) and len(body["cells"]) == 60
    first = body["cells"][0]
    assert {"row", "col", "box", "probability", "grades", "heatmap"} <= set(first)
    assert abs(sum(first["grades"]) - 1) < 1e-3 and "overlay" not in body
    heat = np.array(first["heatmap"])
    assert heat.shape == (16, 16) and heat.min() >= 0 and heat.max() <= 1
    flagged = np.array([c["flagged"] for c in body["cells"]])
    assert (flagged == (cells.level >= 2)).mean() > 0.75
    assert body["summary"]["flagged"] == int(flagged.sum())


def test_module_as_csv_and_with_a_given_type(client, module_png):
    content, _ = module_png
    csv = client.post("/predict/module", params={"output": "csv", "type": "poly"}, files={"file": ("m.png", content)})
    lines = csv.text.strip().split("\n")
    assert lines[0].startswith("row,col,probability") and len(lines) == 61
    body = client.post(
        "/predict/module", params={"type": "mono", "heatmaps": False}, files={"file": ("m.png", content)}
    )
    assert body.json()["type"] == "mono" and body.json()["type_given"] and "overlay" not in body.json()


def test_single_cells(client):
    cells = synthetic_cells(per_module=4, modules=1, size=64, seed=5)
    files = []
    for i, image in enumerate(cells.images):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        files.append(("files", (f"cell{i}.png", buffer.getvalue())))
    body = client.post("/predict/cells", files=files).json()
    assert [c["file"] for c in body["cells"]] == [f"cell{i}.png" for i in range(4)]


def test_bad_requests(client, module_png):
    content, _ = module_png
    assert client.post("/predict/module", files={"file": ("x.png", b"nope")}).status_code == 422
    assert client.post("/predict/module", params={"rows": 6}, files={"file": ("m.png", content)}).status_code == 422
    too_many = client.post("/predict/module", params={"rows": 40, "cols": 40}, files={"file": ("m.png", content)})
    assert too_many.status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_cli_predicts_a_module(models, module_png, tmp_path, capsys):
    content, _ = module_png
    (tmp_path / "m.png").write_bytes(content)
    assert main(["predict", str(tmp_path / "m.png"), "--models", str(models), "--out", str(tmp_path / "o.csv")]) == 0
    assert len((tmp_path / "o.csv").read_text().strip().split("\n")) == 61
    assert main(["predict", str(tmp_path / "m.png"), "--models", str(models), "--out", str(tmp_path / "o.png")]) == 0
    assert Image.open(tmp_path / "o.png").size == Image.open(tmp_path / "m.png").size
    assert "6 x 10" in capsys.readouterr().out
