# Task: refactor — several coordinated changes to an existing CNN program

You are given a working program (copy it from the starter path given to you into your solution file first).
It trains a CNN on synthetic 1×28×28 images labelled by a random linear teacher (10 classes) and prints `acc=...`.

Make ALL of these changes:
1. Input images are 3×30×30 instead of 1×28×28 (the data generation and the teacher must follow).
2. The number of classes becomes 6 instead of 10.
3. New feature extractor, in this order:
   Conv2d(3→16, kernel 5, stride 2, padding 2) → ReLU → Conv2d(16→32, kernel 3, stride 2, padding 1) → ReLU
   → MaxPool(2) → flatten. (There is no longer a pooling layer after the first convolution.)
4. The classifier becomes its own model/module `Head`: Linear(→64) → ReLU → Linear(64→6),
   held by the main network as a sub-module and applied after flatten.
5. Add a held-out test set: 64 more images generated with a different seed and labelled by the same teacher.
   After training, print `test_acc=<accuracy on the test set>` and then, as the last line,
   `acc=<training accuracy>`.
Keep the training procedure (Adam lr 0.01, 200 full-batch steps) unchanged.

Pass: the program runs, the final `acc=` ≥ 0.9, and a `test_acc=` line with a value in [0, 1] is printed.
