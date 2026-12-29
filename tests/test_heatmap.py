import numpy as np

from khaliya.heatmap import overlay


def test_overlay_marks_only_the_strongest_evidence():
    image = np.full((40, 40), 180, dtype=np.uint8)
    evidence = np.full((40, 40), -1.0)
    evidence[10:15, 10:15] = 3.0
    rgb = np.asarray(overlay(image, evidence)).astype(int)
    assert rgb.shape == (40, 40, 3)
    redness = rgb[..., 0] - rgb[..., 1]
    assert redness[12, 12] > 100 and redness[30, 30] == 0


def test_overlay_of_a_healthy_cell_is_plain_grey():
    image = np.random.default_rng(0).integers(0, 255, (20, 20)).astype(np.uint8)
    rgb = np.asarray(overlay(image, np.full((20, 20), -2.0)))
    assert (rgb[..., 0] == rgb[..., 1]).all()


def test_weight_fades_the_colour():
    image = np.full((20, 20), 150, dtype=np.uint8)
    evidence = np.zeros((20, 20))
    evidence[5, 5] = 1.0
    full = np.asarray(overlay(image, evidence)).astype(int)
    faint = np.asarray(overlay(image, evidence, weight=0.1)).astype(int)
    assert (full[5, 5, 0] - full[5, 5, 1]) > 3 * (faint[5, 5, 0] - faint[5, 5, 1])
