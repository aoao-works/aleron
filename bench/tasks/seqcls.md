# Task: seqcls — token sequences from CSV, embedding classifier, minibatches

Files (in the working directory; copies are in `bench/data/seqcls/`): `train.csv` (1000 rows), `test.csv` (300 rows).
Each has a header line, then 16 integer token ids `t0..t15` (vocabulary 0..39) and an integer class `label` (0..2) as the last column.

1. Load both files; the token ids are integer indices into an embedding table.
2. Model: Embedding(40→16) → mean over the 16 positions → Linear(16→3). Cross-entropy, Adam lr 0.02.
3. Train 20 epochs with minibatches of 50, reshuffling every epoch.
4. Print, as the last line, `test_acc=<accuracy on test.csv>`.

Pass: `test_acc=` ≥ 0.95.
