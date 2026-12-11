## Machine learning
```aleron
model Net = Linear(6 -> 64) |> relu |> Dropout(0.1) |> Linear(64 -> 4)

def load(path):
    d = read_csv(path, cols=7, header=True)?      # numeric tensor, all 7 columns
    ok((d[:, :6], cast(d[:, 6], i64)))

x, y = load("train.csv")?
xt, yt = load("test.csv")?
mu, sd = mean(x, dim=0), std(x, dim=0) + 1e-6     # training statistics only
x, y = shuffle(((x - mu) / sd, y), seed=0)
xv, yv = x[:100], y[:100]                         # no validation file: hold out training rows
xs, ys = x[100:], y[100:]
m = Net(seed=0)                                   # everything random takes seed=
opt = adam(m, lr=0.01)
best, best_m = -1.0, copy(m)
for e in range(30):
    for xb, yb in batches((xs, ys), size=32, seed=e):
        loss = step(opt, cross_entropy(m(xb), yb))        # zero_grad, backward, step; a Float
    acc = accuracy(m(xv), yv)
    if acc > best: best, best_m = acc, copy(m)
print(f"val={best:.4f} test={accuracy(best_m((xt - mu) / sd), yt):.4f}")
```
Models that are not a pipeline (no `__init__`, no `super`; other models can be fields):
```aleron
model Block:
    q, k, v: Linear(32 -> 32)
    ln: LayerNorm(32)
    def forward(self, h):
        a = softmax(self.q(h) @ transpose(self.k(h), 1, 2) / sqrt(32.0), dim=-1)
        h + self.ln(a @ self.v(h))
```
The choice of epoch or settings never uses test data, nor the accuracy on rows the model trains on.
Layers: Linear(i -> o) Conv2d(i -> o, k=3, stride=1, pad=0) MaxPool2d(k) Embedding(v -> d) LayerNorm(d) Dropout(p). Optimizers: adam sgd. Losses: cross_entropy mse (`item(mse(a, b))` is a Float). Tensors, as in PyTorch: randn([2, 3], seed=0) randint([n], lo, hi, seed=0) concat(list, dim=1) stack reshape transpose flatten argmax sum mean cast(x, f32) item x.shape take(x, idx) save_model load_model.
