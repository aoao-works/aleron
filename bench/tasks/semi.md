# Task: semi — autoencoder pretraining on unlabeled data, then a frozen-encoder classifier

Files (in the working directory; copies are in `bench/data/semi/`), each with a header line:
- `unlabeled.csv`: 2000 rows of 20 numeric features `x0..x19` (no label column)
- `train.csv` (100 rows), `val.csv` (200), `test.csv` (300): the same 20 features, then an integer `label` (0..3)
The features are on very different scales.

1. Load the four files. If any file cannot be read, print exactly one line `error: cannot read <filename>`
   (any text may follow the filename on the same line), do not train, and end without a crash/traceback.
2. Standardize all features with the mean and standard deviation of **unlabeled.csv** (applied to all four sets).
3. Encoder: Linear(20→32) → ReLU → Linear(32→8). Decoder: Linear(8→32) → ReLU → Linear(32→20).
4. Pretraining: train encoder + decoder to reconstruct the unlabeled data (MSE), minibatches of 100 reshuffled every
   epoch, 15 epochs, Adam lr 0.005. Then print `recon=<reconstruction MSE over the whole unlabeled set>`.
5. Classifier: a head Linear(8→4) on top of the encoder. The encoder is **frozen** (its weights must not change from
   here on); train only the head on `train.csv`: minibatches of 20 reshuffled every epoch, Adam lr 0.01, cross-entropy,
   at most 60 epochs. Early stopping on validation accuracy with patience 5 (stop when it has not improved strictly
   on its best for 5 consecutive epochs).
6. Print `best_epoch=<e>`, `best_val_acc=<acc>` and, as the last line, `test_acc=<test accuracy as of the best epoch>`.

The grader runs your program twice: once with all files, once with `unlabeled.csv` missing.
Pass: run 1 prints `recon=` < 0.05, `best_epoch=`, `best_val_acc=` and `test_acc=` ≥ 0.7;
run 2 prints a line starting with `error: cannot read unlabeled.csv` and no traceback.
