import numpy as np

from conftest import synthetic_cells
from khaliya.data import resize, split, test_modules
from khaliya.features import extract, normalise
from khaliya.metrics import expected, report


def test_held_out_modules_never_share_cells_with_training(cells):
    train, test = split(cells)
    assert set(train.module).isdisjoint(test.module)
    assert len(train) + len(test) == len(cells)
    assert len(np.unique(test.module)) == 2


def test_held_out_modules_span_both_cell_types():
    cells = synthetic_cells(modules=20)
    held = test_modules(cells)
    types = {bool(cells.mono[cells.module == m][0]) for m in held}
    assert types == {True, False}


def test_resize_and_normalise(cells):
    small = resize(cells.images, 32)
    assert small.shape == (len(cells), 32, 32) and small.dtype == np.uint8
    x = normalise(cells.images)
    assert np.allclose(np.median(x.reshape(len(x), -1), axis=1), 1.0, atol=0.02)


def test_features_ignore_exposure_and_orientation(cells):
    base = extract(cells.images[:5], cells.mono[:5])
    darker = extract((cells.images[:5] * 0.7).astype(np.uint8), cells.mono[:5])
    turned = extract(np.rot90(cells.images[:5], axes=(1, 2)).copy(), cells.mono[:5])
    assert base.shape[0] == 5 and np.isfinite(base).all()
    np.testing.assert_allclose(base, darker, atol=0.05)
    np.testing.assert_allclose(base, turned, atol=0.02)


def test_report_scores_a_perfect_prediction():
    level = np.array([0, 1, 2, 3, 0, 3])
    proba = np.eye(4)[level]
    r = report(level, proba)
    assert r["accuracy"] == 1 and r["defect_f1"] == 1 and r["mae"] == 0 and r["auc"] == 1
    np.testing.assert_allclose(expected(proba), level / 3)
