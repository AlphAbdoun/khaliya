import numpy as np
import torch

from khaliya.cnn import CellNet, TrainConfig, augment, inputs
from khaliya.data import split
from khaliya.metrics import report


def test_inputs_carry_the_cell_type(cells):
    x = inputs(cells)
    assert x.shape == (len(cells), 2, 64, 64)
    assert (x[cells.mono, 1] == 1).all() and (x[~cells.mono, 1] == 0).all()


def test_augmentation_keeps_shape_and_type_plane(cells):
    x = torch.tensor(inputs(cells)[:8])
    out = augment(x, torch.Generator().manual_seed(1))
    assert out.shape == x.shape
    assert torch.equal(out[:, 1], x[:, 1])


def test_network_learns_cracks_and_round_trips(cells, tmp_path):
    train, test = split(cells)
    model = CellNet(TrainConfig(epochs=12, batch=16, width=8, threads=2)).fit(train)
    proba = model.proba(test)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)
    assert report(test.level, proba)["defect_f1"] > 0.8
    model.save(tmp_path / "net")
    np.testing.assert_allclose(CellNet.load(tmp_path / "net").proba(test), proba, atol=1e-6)
