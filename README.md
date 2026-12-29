# Khaliya

Defect detection in solar cells from electroluminescence (EL) images. EL imaging makes a module glow under current, so cracks, broken fingers and inactive areas show up dark. Khaliya grades each cell from functional to defective and says where the defect is.

Trained and tested on the ELPV dataset: 2,624 cells of 300 by 300 pixels from 44 mono- and polycrystalline modules, each graded by experts with a defect probability of 0, 1/3, 2/3 or 1. Whole modules are held out for testing, so no cell is scored by a model that saw its neighbours.

Work in progress, built in four steps: see [docs/PLAN.md](docs/PLAN.md). Results so far are in [docs/RESULTS.md](docs/RESULTS.md).

```bash
pip install -e ".[data,dev,deep,serve]"
khaliya fetch --data data
khaliya train --model features --no-cv --data data --save-model models/features
khaliya train-ensemble --data data --save-model models/ensemble
khaliya train-type --data data --save-model models/celltype.joblib
khaliya sample 28 --out module28.png
khaliya predict module28.png --models models
khaliya serve --models models
pytest
```

On the 9 held-out modules, cut from whole module images, it flags defective cells with 92 % precision and an F1 of 0.76, and its stated defect probability is within 4 points of the observed rate. The service is described in [docs/SERVICE.md](docs/SERVICE.md).

## Data

ELPV dataset (C. Buerhop-Lutz, S. Deitsch and others, ZAE Bayern, 2018), published at github.com/zae-bayern/elpv-dataset and installed from PyPI as `elpv-dataset`. The images are licensed CC BY-NC-SA 4.0 and are not stored in this repository.

## License

MIT for the code.
