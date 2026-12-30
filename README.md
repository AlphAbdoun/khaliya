# Khaliya

Defect detection in solar cells from electroluminescence (EL) images. EL imaging makes a module glow under current, so cracks, broken fingers and inactive areas show up dark. Give Khaliya an EL image of a whole module and it cuts out every cell, works out whether the cells are mono- or polycrystalline, and gives each cell a calibrated defect probability and a heat map of where the defect is.

Trained and tested on the ELPV dataset: 2,624 cells from 44 modules, each graded by experts with a defect probability of 0, 1/3, 2/3 or 1. Nine whole modules are held out for testing, so no cell is scored by a model that saw its neighbours.

![A mono test module in the viewer: cells coloured by defect probability, heat maps, the experts' grades and a zoom on one cell](docs/img/viewer-mono.png)

## Results

On the 9 held-out modules, working from whole module images, Khaliya flags defective cells with **92 % precision** and an **F1 of 0.76**. Its stated probability is within 4 points of the observed defect rate. A module takes about 5 seconds on 4 CPU cores.

| Model, test modules | Defect F1 | Precision | AUC | Calibration error |
|---|---|---|---|---|
| Boosting on hand-made image features | 0.733 | 0.814 | 0.838 | 0.089 |
| Small CNN from scratch | 0.744 | 0.930 | 0.845 | 0.061 |
| Residual ensemble, ordinal head | 0.752 | 0.916 | 0.894 | 0.078 |
| **Ensemble + a quarter of boosting** | **0.767** | **0.926** | 0.877 | **0.037** |
| The same, cut from whole module images | 0.759 | 0.924 | 0.874 | 0.039 |

Scores vary a lot between modules. Badly damaged modules reach an F1 of 0.96 to 0.98, while a module whose defects are only fine cracks has almost all of them missed. The per-module table, cross-validation scores and heat map checks are in [docs/RESULTS.md](docs/RESULTS.md).

## How it works

```
module image -> cut along the dark gaps (layout from the image's shape) -> 2,624-cell-trained type detector
            -> per cell: median-normalised 128 px image
            -> 5 residual CNNs (one per fold, ordinal head, 8 flips and turns) + boosting on image features
            -> calibration fitted on out-of-fold scores -> probability over 4 grades, heat map (class activation)
            -> JSON, CSV or an annotated picture -> viewer
```

- **Honest evaluation:** whole modules are held out, and the blend weight, calibration and flagging rule are fitted on out-of-fold scores of the 35 training modules only.
- **Ordinal grades:** the networks predict one defect score and three ordered thresholds, so a cell can never be more likely graded 1 than 2/3 while being less likely defective.
- **Calibration:** each threshold gets its own slope and offset, which removes the bias that class weighting puts on mid-range probabilities.

## Run it

With Docker, from a clean checkout:

```bash
docker compose up
```

This loads the dataset, trains the models on first start (about 25 minutes on 4 CPU cores), serves them on port 8000 and opens the viewer on http://localhost:8080, where the nine test modules can be opened in one click.

Without Docker:

```bash
pip install -e ".[data,dev,deep,serve]"
khaliya fetch --data data
khaliya train --model features --no-cv --data data --save-model models/features
khaliya train-ensemble --data data --save-model models/ensemble
khaliya train-type --data data --save-model models/celltype.joblib
khaliya sample 28 --out module28.png
khaliya predict module28.png --models models       # a grid of probabilities in the terminal
khaliya serve --models models                      # HTTP service on :8000
cd viewer && npm ci && npm run dev                 # viewer on :5173, calls the service through /api
```

The service and its HTTP interface are described in [docs/SERVICE.md](docs/SERVICE.md).

## The viewer

![A poly test module: most cracked cells flagged, two missed, no false alarms](docs/img/viewer-poly.png)

- The module with every cell bordered and tinted by its defect probability, its heat map, and white rings on the cells the experts graded defective when a test module is open.
- A slider moves the flagging threshold, and the counts of caught, missed and falsely flagged cells follow.
- Clicking a cell shows it enlarged with its heat map, its probability for each of the four grades and the experts' grade.
- Cell type and layout are detected, and can be set by hand. The CSV button downloads the scores.

## Tests

```bash
pytest                          # 32 tests: data split, features, networks, calibration, cutting, service
cd viewer && npm test           # colours, agreement counts, rankings
```

CI runs both, checks formatting and builds the Docker images.

## Data

ELPV dataset (C. Buerhop-Lutz, S. Deitsch and others, ZAE Bayern, 2018), published at github.com/zae-bayern/elpv-dataset and installed from PyPI as `elpv-dataset`. The images are licensed CC BY-NC-SA 4.0 and are not stored in this repository; the screenshots show cells from the dataset's test modules.

## License

MIT for the code.
