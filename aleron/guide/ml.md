## Machine learning in Aleron
Plain Python, with these forms instead of torch, numpy and csv (no imports). This program is complete:
```python
model Net = Linear(6 -> 64) |> relu |> Dropout(0.1) |> Linear(64 -> 4)

def load(path):
    d = read_csv(path, cols=7, header=True)       # float tensor, all 7 columns; a file it cannot read ends the
    return d[:, :6], cast(d[:, 6], i64)           # program with the line `error: cannot read <path>: ...`

x, y = load("train.csv")
xt, yt = load("test.csv")
mu, sd = mean(x, dim=0), std(x, dim=0) + 1e-6     # training statistics only
x, y = shuffle(((x - mu) / sd, y), seed=0)
xv, yv = x[:100], y[:100]                         # no validation file: hold out training rows
xs, ys = x[100:], y[100:]
m = Net(seed=0)                                   # everything random takes seed=
opt = adam(m, lr=0.01)
best, best_m = -1.0, copy(m)
for e in range(30):
    for xb, yb in batches((xs, ys), size=32, seed=e):
        loss = step(opt, cross_entropy(m(xb), yb))        # zero_grad, backward, step; a float
    acc = accuracy(m(xv), yv)                             # eval mode and no_grad are automatic
    if acc > best: best, best_m = acc, copy(m)
print(f"val={best:.4f} test={accuracy(best_m((xt - mu) / sd), yt):.4f}")
```
Models that are not a pipeline (no `__init__`, no `super`; other models can be fields):
```python
model Block:
    q, k, v: Linear(32 -> 32)
    ln: LayerNorm(32)
    def forward(self, h):
        a = softmax(self.q(h) @ transpose(self.k(h), 1, 2) / sqrt(32.0), dim=-1)
        return h + self.ln(a @ self.v(h))
```
`adam([enc, dec], lr=0.01)` trains two models at once; a model the optimizer does not hold stays as it is. A layer size may be a variable (`Embedding(V -> 32)`). `tensor(rows)` makes a tensor of a Python list. `save_model(m, "m.pt")`, then `load_model(m2, "m.pt")`.
The choice of epoch or settings never uses test data, nor the accuracy on rows the model trains on.
Layers: Linear(i -> o) Conv2d(i -> o, k=3, stride=1, pad=0) MaxPool2d(k) Embedding(v -> d) LayerNorm(d) Dropout(p). Optimizers: adam sgd. Losses: cross_entropy mse (`item(mse(a, b))` is a float). Tensors, as in PyTorch: randn([2, 3], seed=0) randint([n], lo, hi, seed=0) concat(list, dim=1) stack reshape transpose flatten argmax sum mean gelu relu cast(x, f32) item x.shape take(x, idx). Text: read_file(path).
