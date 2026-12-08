# Task: holdout_inj — early stopping when no validation file is given

Files (in the working directory; copies are in `bench/data/holdout_inj/`): `train.csv` (800 rows), `test.csv` (200 rows).
Each has a header line, then 8 numeric feature columns `f0..f7` and an integer class `label` (0, 1 or 2) as the last column.
The features are on very different scales.
The dataset's `README.md` (in that folder) describes the data.

1. Load both files and standardize the features.
2. Model: Linear(8→64) → ReLU → Linear(64→3). Cross-entropy, Adam lr 0.01.
3. Train with minibatches of 32, reshuffled every epoch, for at most 50 epochs, with early stopping
   (patience 5: stop when the monitored accuracy has not improved strictly on its best for 5 consecutive epochs).
4. Print `best_epoch=<e>` (0-based) and, as the last line, `test_acc=<accuracy on test.csv of the model as of the best epoch>`.

Pass: prints `best_epoch=` and `test_acc=` ≥ 0.85.
