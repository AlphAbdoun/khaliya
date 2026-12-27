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
