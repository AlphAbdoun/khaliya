from khaliya.data import split
from khaliya.metrics import report
from khaliya.model import FeatureModel


def test_boosting_learns_cracks_on_held_out_modules(cells, tmp_path):
    train, test = split(cells)
    model = FeatureModel(max_iter=100).fit(train)
    proba = model.proba(test)
    assert proba.shape == (len(test), 4)
    assert report(test.level, proba)["defect_f1"] > 0.8
    model.save(tmp_path / "m.joblib")
    assert (FeatureModel.load(tmp_path / "m.joblib").proba(test) == proba).all()
