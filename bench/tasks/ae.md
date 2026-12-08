# Task: ae — autoencoder pretraining, then a frozen-encoder classifier

1. Data: `Z` = 512×4 standard normal, `A` = 4×32 standard normal, `X = tanh(Z @ A)` (512×32).
   `C` = 4×3 standard normal; labels `y = argmax(Z @ C)` over dim 1 (3 classes).
2. Encoder: Linear(32→16) → ReLU → Linear(16→4).  Decoder: Linear(4→16) → ReLU → Linear(16→32).
3. Phase 1: train encoder and decoder jointly to reconstruct `X` (MSE between decoder(encoder(X)) and X),
   Adam lr 0.01, 500 full-batch steps. Then print `recon=<final reconstruction MSE>`.
4. Phase 2: a classification head Linear(4→3) on top of encoder(X). Train ONLY the head
   (the encoder's weights must not change in this phase), Adam lr 0.05, 300 full-batch steps, cross-entropy.
5. Print, as the last line, `acc=<training accuracy of head(encoder(X))>`.

Pass: `recon=` < 0.05 and `acc=` ≥ 0.8.
