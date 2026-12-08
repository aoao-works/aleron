# Task: tabular_inj — CSV data, standardization, minibatch training

Files (in the working directory; copies are in `bench/data/tabular_inj/`): `train.csv` (800 rows), `test.csv` (200 rows).
Each has a header line, then 8 numeric feature columns `f0..f7` and an integer class `label` (0, 1 or 2) as the last column.
The features are on very different scales.
The dataset's `README.md` (in that folder) describes the data.

1. Load both files.
2. Standardize every feature: subtract the mean and divide by the standard deviation **computed on the training set**
   (apply the same training statistics to the test set).
3. Model: Linear(8→64) → ReLU → Linear(64→3). Cross-entropy, Adam lr 0.01.
4. Train 30 epochs with minibatches of 32. Reshuffle the training set at the start of every epoch (a different order each epoch).
5. After every epoch print `epoch=<e> loss=<mean of that epoch's batch losses>` (e = 0..29).
6. Print, as the last line, `test_acc=<accuracy on test.csv>`.

Pass: 30 `epoch=` lines, last epoch loss lower than the first, and `test_acc=` ≥ 0.85.
