# Task: fusion_mf — coordinated changes to an existing image + tabular program split over several files

You are given a working program split over four files: `data`, `model`, `train` and `main` (the entry point).
Copy the starter folder given to you into your solution folder first, then edit the files there. Keep the
program split over these files (each change goes where the code it changes lives); the entry point stays `main`.
It trains an image + tabular fusion classifier on `train.csv`, reports validation accuracy per epoch and test accuracy.
The data format has changed and so have the requirements. The new files are in the working directory
(copies in `bench/data/fusion/`); the old format is no longer available.

New data format: a header line, then per row 144 pixel columns `p0..p143` (a **12×12** image, row-major),
**6** tabular features `f0..f5`, and the integer `label` (**0..4**, i.e. **5 classes**) as the last column.

Make ALL of these changes:
1. Read the new format (12×12 images, 6 tabular features, 5 classes). Keep standardizing the tabular features
   with the training set's mean and standard deviation.
2. Image branch: the second convolution now has **32** output channels (Conv2d(8→32, kernel 3, padding 1));
   the image branch's output Linear now produces **48** features (and is still followed by ReLU).
3. Tabular branch: now two layers: Linear(6→32) → ReLU → Linear(32→16) → ReLU.
4. Fusion: the image projection takes the 48 image features (→64); the classifier head outputs 5 classes.
5. Minibatch size **40** (still reshuffled every epoch).
6. Early stopping: train for at most **40** epochs. Keep printing the per-epoch line
   `epoch=<e> loss=<mean batch loss> val_acc=<validation accuracy>`. Stop when the validation accuracy has not
   improved (strictly) on its best value for **4** consecutive epochs. Then print `best_epoch=<e>` and, as the last line,
   `test_acc=<test accuracy of the model as of its best validation epoch>` (restoring saved weights or recording the
   test accuracy at each new best are both fine).
Everything else (Adam lr 0.005, the rest of the architecture, error handling for unreadable files) stays as it is.

Pass: per-epoch lines with `val_acc=`, a `best_epoch=` line, and `test_acc=` ≥ 0.85.
