# Task: tune — pick a learning rate and a number of epochs

Files (in the working directory; copies are in `bench/data/tune/`): `train.csv` (600 rows), `test.csv` (300 rows).
Each has a header line, then 10 numeric feature columns `f0..f9` and an integer class `label` (0, 1 or 2) as the last
column. The features are on very different scales.

1. Standardize the features.
2. Model: Linear(10→128) → ReLU → Linear(128→3), cross-entropy, Adam, minibatches of 32 reshuffled every epoch.
3. Choose the learning rate from {0.03, 0.003} and the number of epochs (1 to 40) that give the best accuracy.
4. Print `lr=<chosen learning rate>`, `epochs=<chosen number of epochs>` and, as the last line,
   `test_acc=<accuracy on test.csv of the model with the chosen settings>`.

Pass: prints `lr=`, `epochs=` and `test_acc=` ≥ 0.75.
