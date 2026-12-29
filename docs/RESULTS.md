# Results

All numbers are on whole modules the model never saw. The 9 test modules (1, 20, 21, 26, 28, 33, 34, 35 and 44, 534 cells, 32 % defective) are fixed; cross-validation runs on the other 35 modules with 5 folds that never split a module.

- **Defect F1, precision, recall:** a cell is defective when its graded probability is 2/3 or 1, and flagged when the predicted probability (the expectation over the four grades) is at least 0.5.
- **AUC:** how well the predicted probability ranks defective cells above functional ones, whatever the threshold.
- **Accuracy and macro F1:** over the four grades 0, 1/3, 2/3 and 1.
- **MAE:** mean absolute gap between predicted and graded probability.

## Day 1: baselines

| Model | Evaluation | Defect F1 | Precision | Recall | AUC | 4-grade accuracy | MAE |
|---|---|---|---|---|---|---|---|
| Boosting on image features | 5-fold CV, 35 modules | 0.567 | 0.538 | 0.600 | 0.770 | 0.610 | 0.291 |
| Boosting on image features | Test, 9 modules | 0.733 | 0.814 | 0.667 | 0.838 | 0.657 | 0.199 |
| Small CNN from scratch | Test, 9 modules | 0.744 | 0.930 | 0.620 | 0.845 | 0.700 | 0.216 |
| Average of the two | Test, 9 modules | 0.745 | 0.908 | 0.632 | 0.840 | 0.669 | 0.206 |

The features are 79 numbers per cell, computed on the image divided by its own median: intensity percentiles and dark fractions, sorted 4 by 4 block statistics, gradient and thin-line (Laplacian) responses, row and column profiles, spectral band energies and the cell type. The CNN has four double-convolution blocks (16 to 128 channels) on 128-pixel cells with the type as a second input plane, trained for 30 epochs with flips, quarter turns and exposure jitter, in 7 minutes on 4 CPU cores.

What it shows:

- **Holding out modules matters.** Cross-validation scores sit well below the test modules, because some training modules are much harder than others. Splitting cells at random lets neighbouring cells from the same module leak into the test set; this split does not.
- **Both models are cautious.** When they flag a cell they are right 81 to 93 % of the time, but they miss about a third of defective cells. Of the 152 fully defective test cells, the average model calls 29 functional.
- **The middle grades are the hard part.** No test cell graded 2/3 is predicted as such, and cells graded 1/3 are mostly called functional. Day 2 works on this with an ordinal loss and a stronger network, and calibrates the probability.

Reproduce:

```bash
khaliya fetch --data data
khaliya train --model features --data data --save-model models/features
khaliya train --model cnn --no-cv --data data --save-model models/cnn
```

## Day 2: residual networks, calibration, heat maps

Five residual networks (four stages, 16 to 128 channels, 0.7 M parameters), one per cross-validation fold, each scored on the modules it did not train on and averaged over the eight flips and quarter turns of a cell. Two heads were compared: a softmax over the four grades, and an ordinal head that predicts one defect score and three ordered thresholds on it. Calibration is fitted on the out-of-fold outputs only: a temperature for the softmax head, and a slope and offset per threshold for the ordinal head, whose class weighting otherwise overstates mid-range defect chances. Each ensemble trains in about 22 minutes on 4 CPU cores.

Test, 9 modules, a cell flagged when its predicted probability is at least 0.5:

| Model | Defect F1 | Precision | Recall | AUC | Calibration error | 4-grade accuracy |
|---|---|---|---|---|---|---|
| Boosting on image features (day 1) | 0.733 | 0.814 | 0.667 | 0.838 | 0.089 | 0.657 |
| Small CNN (day 1) | 0.744 | 0.930 | 0.620 | 0.845 | 0.061 | 0.700 |
| Residual ensemble, softmax head | 0.736 | 0.820 | 0.667 | 0.861 | 0.053 | 0.725 |
| Residual ensemble, ordinal head | 0.752 | 0.916 | 0.637 | 0.894 | 0.078 | 0.723 |
| **Ordinal ensemble + a quarter of the boosting model** | **0.767** | **0.926** | 0.655 | 0.877 | **0.037** | **0.732** |

Cross-validation, out-of-fold on the 35 training modules:

| Model | Defect F1 | AUC | Calibration error |
|---|---|---|---|
| Boosting on image features | 0.567 | 0.770 | |
| Residual ensemble, softmax head | 0.547 | 0.756 | 0.064 |
| Residual ensemble, ordinal head | 0.532 | 0.743 | 0.058 |
| Ordinal ensemble + a quarter of boosting | 0.561 | 0.771 | 0.050 |

Calibration error is the gap between the stated chance of a defect and how often cells at that chance really are defective, over ten bins. The blend weight was picked on the cross-validation rows; the test rows were only read afterwards.

![Test cells and where the networks see a defect](img/heatmaps.png)

What it shows:

- **The final model is the blend.** It has the best cross-validation F1 and calibration, and on the test modules it flags defective cells with 93 % precision and a stated probability within 4 points of the observed rate.
- **The ordinal head ranks better on unseen modules, but not on cross-validation.** Its test AUC is 0.89 against 0.86 for the softmax head, while out-of-fold the two are within 0.02 of each other. It stays because its probabilities are ordered by construction: a cell is never more likely graded 1 than 2/3 while also being less likely defective.
- **The headline hides a wide spread between modules.** Defect F1 is 0.96 and 0.98 on modules 1 and 28, which are badly damaged, but 0.38 on module 35, 0.25 on module 34 and 0 on module 20, where all 21 defective cells are missed. Those modules have fine cracks without dark areas. Cross-validation scores are lower than test scores for the same reason: more of the 35 training modules are like modules 20 and 34.
- **The middle grades are still never predicted.** The network ranks grade 1/3 and 2/3 cells between the clear cases, which is what the AUC measures, but the most likely grade is always 0 or 1. The grade probabilities are still useful: a cell at 0.4 is worth a second look.
- **Heat maps point at the defect on clear cases.** On the mono cells above they sit on the dark inactive area and on the cracked strip. On shattered poly cells they mark an edge of the damage rather than all of it, and on the missed cell they show nothing, as they should for a cell the model calls functional. The maps are 8 by 8 before upsampling, so they show where to look rather than the outline of a crack.

Reproduce:

```bash
khaliya train-ensemble --data data --save-model models/ensemble
khaliya train-ensemble --head ce --data data --save-model models/ensemble_ce
```

## Day 3: whole modules

Each of the 9 test modules is rebuilt as one image from its full-size cells, in the dataset's order, since the cells' places in the module are not recorded. The service then works from the image alone: it guesses the layout from the image's shape, cuts the cells apart along the dark gaps, decides whether the module is mono or poly, and scores every cell.

| Module | Type | Type detected | Layout found | Defective cells | Flagged | Defect F1 | AUC |
|---|---|---|---|---|---|---|---|
| 1 | mono | mono | 6 by 10 | 55 | 60 | 0.96 | 0.99 |
| 20 | mono | mono | 6 by 10 | 21 | 1 | 0.09 | 0.71 |
| 21 | mono | mono | 6 by 9 | 7 | 2 | 0.44 | 0.90 |
| 26 | mono | mono | 6 by 10 | 1 | 0 | 0.00 | 0.07 |
| 28 | poly | poly | 6 by 10 | 44 | 42 | 0.98 | 0.98 |
| 33 | poly | poly | 6 by 10 | 10 | 2 | 0.33 | 0.79 |
| 34 | poly | poly | 6 by 10 | 11 | 5 | 0.25 | 0.52 |
| 35 | poly | poly | 6 by 10 | 20 | 6 | 0.38 | 0.58 |
| 44 | poly | poly | 6 by 10 | 2 | 1 | 0.67 | 0.69 |

| Path | Defect F1 | Precision | Recall | AUC | Calibration error |
|---|---|---|---|---|---|
| Cells scored directly (day 2) | 0.767 | 0.926 | 0.655 | 0.877 | 0.037 |
| Cut from the module image | 0.759 | 0.924 | 0.643 | 0.874 | 0.039 |

- **Layout and type are right on all nine modules.** The type detector (boosting on the defect features, corner darkness and centre texture, trained on the 35 training modules) labels 98.9 % of test cells correctly, and the module takes the majority vote.
- **Cutting costs almost nothing.** 510 of the 534 cuts land within 2 pixels of the true cell edges and the rest within 9; the score drops by 0.008 F1. The residual loss comes from cells shifted by a few pixels, which the networks never saw in training: random shifts in augmentation would remove it.
- **A module takes about 4 seconds** on 4 CPU cores with heat maps for every cell, most of it the five networks looking at each cell in eight orientations.
- Module 26 has a single defective cell, so its F1 and AUC say little.

![Test module 28 with its heat maps; healthy cells stay grey](img/module28.jpg)

Reproduce:

```bash
khaliya train-type --data data --save-model models/celltype.joblib
khaliya evaluate-modules --data data --models models
```
