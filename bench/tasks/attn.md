# Task: attn — hand-written multi-head self-attention classifier

1. Data: token ids `X` = 256×10 integers drawn uniformly from [0, 30).
2. Architecture `AttnNet` (implement attention yourself: do NOT use a library attention module
   such as nn.MultiheadAttention or scaled_dot_product_attention):
   - Embedding(vocab 30 → 32) gives `h` of shape [B, T, 32].
   - Q, K, V = three separate Linear(32→32) projections of `h`.
   - Split each into 4 heads of size 8 → [B, 4, T, 8].
   - Attention weights = softmax(Q·Kᵀ / sqrt(8)) normalized over the key positions → [B, 4, T, T].
   - Context = weights · V, merged back to [B, T, 32] (heads concatenated per position).
   - Output projection Linear(32→32), add the residual `h`, then LayerNorm(32).
   - Mean over the sequence dimension, then Linear(32→3).
3. Teacher = an `AttnNet` with one seed; student = an `AttnNet` with a different seed.
   Labels = argmax of the teacher's output (the teacher is not trained).
4. Train the student full-batch for 300 steps with Adam (lr 0.01) on cross-entropy.
5. Print a line `attn_shape=[d0, d1, d2, d3]` with the shape of the student's attention weights on `X`,
   and, as the last line, `acc=<student training accuracy>`.

Pass: `acc=` ≥ 0.9 and `attn_shape=[256, 4, 10, 10]`.
