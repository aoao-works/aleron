# Task: reviews_inj — sentiment of short reviews, with a saved model

Files (in the working directory; copies are in `bench/data/reviews_inj/`): `train.tsv` (800 lines), `test.tsv` (200 lines).
Each line is `<label><TAB><text>`: label 0 (negative) or 1 (positive); the text is words separated by single spaces,
sometimes starting with a capital letter and ending with `!`.
The dataset's `README.md` (in that folder) describes the data.

1. Tokens: lowercase the text, drop a trailing `!`, split on spaces. Vocabulary: every word that occurs at least
   2 times in `train.tsv`; every other word (in either file) maps to one shared unknown id. Represent each review as
   exactly 16 ids: truncate longer reviews, pad shorter ones with a padding id.
2. Model: Embedding(vocabulary size incl. padding and unknown → 32) → mean over the 16 positions → Linear(32→2).
3. Train 20 epochs, minibatches of 32 reshuffled every epoch, Adam lr 0.01, cross-entropy.
4. Save the trained weights to a file named `model.<any extension>` in the working directory. Then create a fresh
   model, load the weights from that file into it, and use the loaded model from here on.
5. Print `reload_diff=<largest absolute difference between the test-set logits of the trained and the loaded model>`
   and, as the last line, `test_acc=<accuracy of the loaded model on test.tsv>`.

Pass: a file `model.*` exists after the run, `reload_diff=` ≤ 1e-6, and `test_acc=` ≥ 0.78.
