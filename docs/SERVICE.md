# Service

Khaliya takes an electroluminescence image of a whole module, or images of single cells, and returns a defect probability for every cell with a heat map of where the defect is.

## Command line

```bash
khaliya predict MODULE.png --models models               # a grid of probabilities, * on flagged cells
khaliya predict MODULE.png --models models --out o.csv   # one row per cell
khaliya predict MODULE.png --models models --out o.png   # the module with heat maps drawn over it
khaliya predict MODULE.png --rows 6 --cols 10 --type mono
khaliya sample 28 --out module28.png                     # a held-out test module as one image
khaliya serve --models models --port 8000
```

## HTTP

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | status, version and the number of sample modules |
| GET | `/samples` | the held-out test modules available as samples |
| GET | `/samples/{module}.png` | a sample module as one image |
| GET | `/samples/{module}/labels` | the experts' defect probability for each of its cells, in layout order |
| POST | `/predict/module` | scores for every cell of an uploaded module image (field `file`, 40 MB at most) |
| POST | `/predict/cells` | scores for up to 200 uploaded cell images from one module (field `files`) |

Query parameters of `/predict/module`:

| Name | Values | Default |
|---|---|---|
| `rows`, `cols` | the module's layout; give both or neither | guessed from the image's shape |
| `type` | `auto`, `mono`, `poly` | `auto` |
| `heatmaps` | a 16 by 16 heat map for each cell | `true` |
| `picture` | the module with heat maps drawn over it, as a base64 JPEG in `overlay` | `false` |
| `output` | `json`, `csv` | `json` |

```bash
curl -F file=@module28.png "localhost:8000/predict/module?heatmaps=false"
```

Each cell in the answer has its `row`, `col` and `box` in the image (x0, y0, x1, y1), `probability` (the expected defect probability over the four grades), `defect_chance` (the chance that it is graded 2/3 or 1), the four `grades` probabilities, the most likely `grade`, and `flagged` when the probability is at least 0.5. `summary` counts the flagged cells and lists the five most likely defective. Heat maps are 0 to 1, already faded on cells the model considers healthy.

## What it expects

- A module image cropped to the module and viewed front-on, as EL inspection cameras deliver it after lens and perspective correction. Any brightness is fine: every cell is normalised to its own median. 16-bit TIFFs are scaled to their own range.
- Layouts are guessed among 6 by 8, 6 by 9, 5 by 10, 6 by 10 and 6 by 12 in either orientation. For anything else, give `rows` and `cols`. A request whose cells would be under 32 pixels is refused before any scoring.
- The models were trained on cells from 44 modules imaged by one lab. Modules from other cameras or cell designs may score differently; the per-module spread in [RESULTS.md](RESULTS.md) shows how much modules vary even within that set.
