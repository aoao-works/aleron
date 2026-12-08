# Task: mlp — MLP classifier on synthetic data

1. Data: `X` = 512×20 standard-normal float32 tensor (any seed).
   Teacher matrix `W` = 20×4 standard normal (another seed).
   Labels `y` = argmax over dim 1 of `X @ W` (4 classes, integer labels).
2. Model: Linear(20→32) → ReLU → Linear(32→4).
3. Train full-batch for 300 steps with Adam (lr 0.01) on cross-entropy loss.
4. Print, as the last line of output, `acc=<training accuracy as a number in [0,1]>`.

Pass: the `acc=` value is ≥ 0.95.
