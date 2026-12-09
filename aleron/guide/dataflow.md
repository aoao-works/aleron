# The checks for wrong results that run fine (test data, early stopping, shuffling)

- A file whose path contains `test` or `holdout` is test data. Evaluating/printing it is fine anywhere, also inside the training loop. It must not be trained on (E0601), used for statistics that transform data (E0602: normalize with the *training* mean/std), or decide anything in a loop (E0603: an `if` that assigns/breaks on a test metric). `val.csv` may decide.
- Early stopping / best epoch must be decided on rows the model does not train on (W0605). No validation file? `let sh = shuffle(d, seed=0)`, `let tr = sh[:640]`, `let va = sh[640:]`; normalize with `tr`.
- After selecting a best epoch, report that epoch's model (`copy(m)` snapshot, or record the test score when validation improves), not the last one (W0606).
- Shuffle inputs and targets with the same permutation (E0604; `batches((x, y), ...)` and `shuffle((x, y), ...)` do). `cross_entropy` takes logits, never `softmax` output (E0307).
- An optimizer updates only the model it was created from (E0605): after re-creating or reloading a model, create a new optimizer for it.
- A `let` that is never read (W0108) is often the bug (test labels read, score computed against the training labels). Use it, or name it `_x`.
