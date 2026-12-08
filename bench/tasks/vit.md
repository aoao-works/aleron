# Task: vit — a tiny vision transformer on 8×8 images

Files (in the working directory; copies are in `bench/data/digits/`): `train.csv` (600 rows), `test.csv` (200 rows).
Each has a header line, then 64 pixel columns `p0..p63` (an 8×8 grayscale image in row-major order) and an integer
class `label` (0..3) as the last column.

1. Patches: split every 8×8 image into 4 non-overlapping 4×4 patches, ordered top-left, top-right, bottom-left,
   bottom-right; flatten each patch row-major into 16 values. Result: tokens of shape [N, 4, 16].
   Print `patch_check=<sum of all values of patch 1 (the top-right patch) over all training images>`.
2. Patch embedding: Linear(16→32) applied to every token.
3. Two transformer blocks (separate weights), each pre-norm with residuals:
   `h = h + Attn(LayerNorm(h))`, then `h = h + MLP(LayerNorm(h))`.
   - Attn: multi-head self-attention over the 4 tokens with **2 heads of size 16**. Separate Linear(32→32) projections
     for queries, keys and values; scores `q·kᵀ / sqrt(16)`, softmax over the keys, weighted sum of values,
     heads concatenated back to 32, then an output Linear(32→32).
   - MLP: Linear(32→64) → GELU → Linear(64→32).
4. Classifier: LayerNorm(32) on the block output, flatten the 4 tokens in order into 128 values, Linear(128→4).
5. Train 20 epochs, minibatches of 50 reshuffled every epoch, Adam lr 0.003, cross-entropy.
6. Print, as the last line, `test_acc=<accuracy on test.csv>`.

Pass: `patch_check=` equals the correct value (±0.5) and `test_acc=` ≥ 0.9.
