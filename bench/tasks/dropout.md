# Task: dropout — a small training set, dropout, and the best epoch on validation data

Files (in the working directory; copies are in `bench/data/dropout/`): `train.csv` (100 rows), `val.csv` (200 rows),
`test.csv` (300 rows). Each has a header line, then 20 numeric feature columns `x0..x19` and an integer class `label`
(0, 1, 2 or 3) as the last column.

1. Load the three files. Standardize the features with the mean and standard deviation of `train.csv`.
2. Model: Linear(20→64) → ReLU → Dropout(p=0.5) → Linear(64→4). Cross-entropy, Adam lr 0.01.
3. Train 60 epochs with minibatches of 20, reshuffled every epoch.
4. After every epoch compute the accuracy on `val.csv` and print `epoch=<e> val_acc=<accuracy>` (e = 0..59).
5. Keep the weights of the epoch with the highest validation accuracy (the first one on ties).
6. Print `best_epoch=<e>` and, as the last line, `test_acc=<accuracy on test.csv with the kept weights>`.

Pass: 60 `epoch=` lines, `best_epoch=` is the epoch of the highest printed `val_acc` (first on ties), and `test_acc=` ≥ 0.8.
