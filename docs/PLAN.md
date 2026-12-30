# Plan

Four steps, each ending with tests passing and results written down.

## Day 1: data and baselines (done)
- Load the ELPV cells with their module ids; hold out 9 of the 44 modules for the final test, chosen to span mono and poly modules from nearly flawless to badly damaged.
- Grouped cross-validation on the other 35 modules, never splitting a module.
- Gradient boosting on hand-made features (exposure-normalised intensity, sorted block statistics, edges, thin-line response, spectrum) against a small CNN trained from scratch.

## Day 2: a stronger image model (done)
- Wider residual network, an ordinal loss over the four grades, mono/poly conditioning, test-time flips.
- Ensemble across folds, temperature-scaled so the stated defect probability matches how often cells are defective.
- Heat maps of where the network sees a defect (class activation maps), checked by eye against the cracks.

## Day 3: modules and service (done)
- Rebuild each held-out module as its 6 by 10 grid of cells; split an uploaded module image into cells along its dark cell gaps.
- Score a module: per-cell probability, worst cells first, share of defective cells.
- FastAPI service and command line: upload a cell or module image, get scores, heat maps as PNG, and a CSV.

## Day 4: viewer and packaging (done)
- Web viewer: module grid coloured by defect probability, cell zoom with heat map, filters by grade.
- Docker Compose, CI, README with results and screenshots.
