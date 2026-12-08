# Task: digits — small images from CSV, CNN, minibatches

Files (in the working directory; copies are in `bench/data/digits/`): `train.csv` (600 rows), `test.csv` (200 rows).
Each has a header line, then 64 pixel columns `p0..p63` (an 8×8 grayscale image in row-major order, values in [0, 1])
and an integer class `label` (0..3) as the last column.

1. Load both files and turn the pixels into images of shape [N, 1, 8, 8].
2. Model: Conv2d(1→8, kernel 3, padding 1) → ReLU → MaxPool 2 → Conv2d(8→16, kernel 3, padding 1) → ReLU → MaxPool 2
   → flatten → Linear(→4). Cross-entropy, Adam lr 0.01.
3. Train 15 epochs with minibatches of 64, reshuffling every epoch (the last partial batch may be dropped).
4. Print, as the last line, `test_acc=<accuracy on test.csv>`.

Pass: `test_acc=` ≥ 0.9.
