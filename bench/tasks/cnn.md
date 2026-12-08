# Task: cnn — small CNN on synthetic images

1. Data: `X` = 64×1×16×16 standard normal (N, C, H, W).
   Teacher `Wt` = 256×4 standard normal. Labels = argmax over dim 1 of `flatten(X) @ Wt`
   (flatten each image to a 256-vector; 4 classes).
2. Model, exactly in this order:
   Conv2d(1→8, kernel 3, padding 1) → ReLU → MaxPool(2)
   → Conv2d(8→16, kernel 3, padding 0) → ReLU → MaxPool(2)
   → flatten → Linear(→4).
3. Train full-batch for 200 steps with Adam (lr 0.01) on cross-entropy loss.
4. Print, as the last line of output, `acc=<training accuracy>`.

Pass: the `acc=` value is ≥ 0.9.
