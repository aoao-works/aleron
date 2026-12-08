# Task: regression — linear regression with noise

1. Data: `X` = 256×8 standard normal. `w_true` = 8×1 standard normal.
   `noise` = 256×1 standard normal multiplied by 0.1.
   Target `y = X @ w_true + noise` (shape 256×1).
2. Model: a single linear layer 8→1 (with bias).
3. Train full-batch for 300 steps with SGD (lr 0.05) on mean squared error.
4. Print, as the last line of output, `mse=<final training MSE>`.

Pass: the `mse=` value is < 0.02.
