import numpy as np
from PIL import Image

from conftest import synthetic_cells
from khaliya.module import crop, layout, mosaic, split, to_grey


def test_layouts_of_the_dataset_modules():
    assert layout(60) == (6, 10) and layout(72) == (6, 12) and layout(48) == (6, 8)
    assert layout(24) == (4, 6)


def test_split_recovers_every_cell_of_a_mosaic():
    cells = synthetic_cells(per_module=60, modules=1, size=80, seed=3).images
    image = mosaic(cells, 6, 10, gap=7)
    cuts = split(image, 6, 10)
    assert [(c.row, c.col) for c in cuts[:3]] == [(0, 0), (0, 1), (0, 2)]
    for i, cut in enumerate(cuts):
        r, c = divmod(i, 10)
        x0, y0, x1, y1 = cut.box
        assert abs(x0 - (7 + c * 87)) <= 2 and abs(y0 - (7 + r * 87)) <= 2
        assert abs((x1 - x0) - 80) <= 3 and abs((y1 - y0) - 80) <= 3
    back = crop(image, cuts, 80).astype(float)
    # Pixel noise and thin cracks do not survive a 2-pixel shift, so cells are compared on brightness.
    mean_back, mean_true = back.mean(axis=(1, 2)), cells.mean(axis=(1, 2))
    assert np.abs(mean_back - mean_true).max() < 12
    assert np.corrcoef(mean_back, mean_true)[0, 1] > 0.99


def test_split_copes_with_uneven_spacing():
    cells = synthetic_cells(per_module=60, modules=1, size=60, seed=4).images
    image = mosaic(cells, 6, 10, gap=5)
    stretched = np.asarray(Image.fromarray(image).resize((int(image.shape[1] * 1.13), image.shape[0])))
    cuts = split(stretched, 6, 10)
    widths = [c.box[2] - c.box[0] for c in cuts]
    assert max(widths) - min(widths) <= 4


def test_sixteen_bit_frames_are_scaled():
    frame = Image.fromarray((np.linspace(0, 60000, 64 * 64).reshape(64, 64)).astype(np.uint16))
    grey = to_grey(frame)
    assert grey.dtype == np.uint8 and grey.max() == 255 and grey.min() == 0
