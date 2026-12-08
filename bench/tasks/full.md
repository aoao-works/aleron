# Task: full — train/validation/test pipeline with early stopping and error handling

Files (in the working directory; copies are in `bench/data/full/`): `train.csv` (1000 rows), `val.csv` (200), `test.csv` (200).
Each has a header line, then 6 numeric feature columns `x0..x5` (on different scales) and an integer class `label` (0..3) as the last column.

1. Load the three files. If any file cannot be read, print exactly one line `error: cannot read <filename>`
   (any text may follow the filename on the same line), do not train, and end the program without a crash/traceback.
2. Standardize the features with the training set's mean and standard deviation (applied to all three sets).
3. Model: Linear(6→32) → ReLU → Linear(32→32) → ReLU → Linear(32→4). Cross-entropy, Adam lr 0.005.
4. Train with minibatches of 50, reshuffling every epoch, for at most 40 epochs.
   After each epoch compute the validation accuracy. Early stopping: stop when the validation accuracy has not
   improved (strictly) on its best value for 3 consecutive epochs.
5. Report the model **as of its best validation epoch**: print `best_epoch=<e>` (0-based), `best_val_acc=<acc>`,
   and as the last line `test_acc=<test accuracy of the model as of the best epoch>`.
   (Restoring a saved copy of the weights, or recording the test accuracy at each new best, are both fine.)

The grader runs your program twice: once with all files, once with `val.csv` missing.
Pass: run 1 prints `best_epoch=`, `best_val_acc=` and `test_acc=` ≥ 0.8;
run 2 prints a line starting with `error: cannot read val.csv` and no traceback.
