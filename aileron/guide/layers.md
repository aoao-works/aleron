# Layer shapes, nested models, model parameters, train/eval mode

```
Linear(i -> o)                        [..., i] -> [..., o]
Conv2d(i -> o, k=K, stride=1, pad=0)  [N, i, H, W] -> [N, o, (H+2p-K)/s+1, (W+2p-K)/s+1] (floor)
MaxPool2d(k)                          [N, C, H, W] -> [N, C, H/k, W/k]
Embedding(v -> d)                     Tensor[i64, ...S] -> Tensor[f32, ...S, d]
LayerNorm(d)                          [..., d] -> [..., d]
Dropout(p)                            [...S] -> [...S], training only
```
Sizes may be expressions (`Linear(16 * (SIDE / 4) * (SIDE / 4) -> 10)`); unsure of a size, guess: the checker reports the real one. A size known only at run time (vocabulary, classes) is a model parameter: `model Bag(vocab: Int) { emb: Embedding(vocab -> 32) }`, created with `Bag(vocab=v, seed=0)` and loaded with `load_model(Bag, path, vocab=v)`; shapes then use `v`. A field may be reused. A field may hold another model (`head: Head`; each field gets its own initial weights from the one `seed=`); a model with `fn forward(self, x)` inside is callable (`m.head(x)`); other fns inside take `self` and are called as `m.head.score(x)`. Train/eval mode is automatic: calls whose result never reaches a `step` loss run without autograd (Dropout off).
