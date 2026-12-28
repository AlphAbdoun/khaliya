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


def test_ordinal_probabilities_are_ordered_and_sum_to_one():
    from khaliya.cnn import to_proba

    raw = torch.tensor([[4.0, 0.0, -4.0], [-1.0, 2.0, 3.0], [9.0, 9.0, 9.0]])
    p = to_proba(raw, ordinal=True)
    np.testing.assert_allclose(p.sum(dim=1).numpy(), 1, atol=1e-6)
    assert (p >= 0).all()
    assert p[2].argmax() == 3 and p[0].argmax() in (1, 2)
    sharper = to_proba(raw, ordinal=True, temperature=0.5)
    assert sharper[2, 3] > p[2, 3]


def test_ordinal_loss_prefers_near_misses():
    from khaliya.cnn import ordinal_loss

    weight = torch.ones(4)
    level = torch.tensor([3])
    near = ordinal_loss(torch.tensor([[5.0, 5.0, -1.0]]), level, weight)
    far = ordinal_loss(torch.tensor([[-5.0, -5.0, -5.0]]), level, weight)
    assert near < far


def test_views_round_trip():
    from khaliya.cnn import VIEWS, unview, view

    x = torch.arange(16.0).reshape(1, 4, 4)
    for k, flip in VIEWS:
        assert torch.equal(unview(view(x, k, flip), k, flip), x)
    assert len({tuple(view(x, k, f).flatten().tolist()) for k, f in VIEWS}) == 8


def test_heat_map_points_at_the_crack(cells):
    train, test = split(cells)
    config = TrainConfig(epochs=12, batch=16, width=8, threads=2, arch="residual", head="ordinal", tta=True)
    model = CellNet(config).fit(train)
    assert report(test.level, model.proba(test))["defect_f1"] > 0.7
    worst = test.subset(test.level == 3)
    maps = model.evidence(worst)
    assert maps.shape == worst.images.shape
    dark = worst.images < np.median(worst.images, axis=(1, 2), keepdims=True) * 0.5
    inside = np.array([m[d].mean() for m, d in zip(maps, dark, strict=True)])
    outside = np.array([m[~d].mean() for m, d in zip(maps, dark, strict=True)])
    assert (inside > outside).mean() > 0.7
