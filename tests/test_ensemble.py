import numpy as np
import torch

from khaliya.cnn import TrainConfig, to_proba
from khaliya.data import split
from khaliya.ensemble import FoldEnsemble, best_threshold, fit_temperature
from khaliya.metrics import calibration_error, report


def test_temperature_undoes_overconfidence():
    rng = np.random.default_rng(0)
    level = rng.integers(0, 4, 2000)
    true_score = (level - 1.5) * 1.2 + rng.normal(0, 1.5, len(level))
    raw = torch.tensor(true_score[:, None] - np.array([-1.8, 0.0, 1.8])[None] / 1.0, dtype=torch.float32) * 3
    t = fit_temperature(raw, level, ordinal=True)
    assert t > 1.5
    before = calibration_error(to_proba(raw, True).numpy(), level)
    after = calibration_error(to_proba(raw, True, t).numpy(), level)
    assert after < before


def test_threshold_maximises_f1():
    score = np.array([0.1, 0.2, 0.35, 0.4, 0.6, 0.8])
    defective = np.array([False, False, True, True, True, True])
    assert 0.2 < best_threshold(score, defective) <= 0.35


def test_fold_ensemble_trains_saves_and_reloads(cells, tmp_path):
    train, test = split(cells)
    config = TrainConfig(epochs=8, batch=16, width=8, threads=2, arch="residual", head="ordinal")
    model = FoldEnsemble(config, folds=3).fit(train, tmp_path / "ens")
    assert model.oof.shape == (len(train), 4) and len(model.members) == 3
    proba = model.proba(test)
    assert report(test.level, proba)["defect_f1"] > 0.7
    again = FoldEnsemble.load(tmp_path / "ens")
    np.testing.assert_allclose(again.proba(test), proba, atol=1e-6)
    assert again.threshold == model.threshold and again.temperature == model.temperature
    resumed = FoldEnsemble(config, folds=3).fit(train, tmp_path / "ens")
    np.testing.assert_allclose(resumed.proba(test), proba, atol=1e-6)
