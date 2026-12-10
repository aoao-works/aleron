## Machine learning in Aleron
Python with PyTorch built in: no imports, no training boilerplate. Write the whole program straight down, modeled on
these two complete ones, and run `check`: it names every wrong name, shape, type and data leak, with the fix. Nothing
needs working out beforehand.
```python
model Net = Linear(6 -> 64) |> relu |> Dropout(0.1) |> Linear(64 -> 4)

def load(path):
    d = read_csv(path, cols=7, header=True)       # floats, all 7 columns; a file it cannot read ends the
    return d[:, :6], d[:, 6].long()               # program with the line `error: cannot read <path>: ...`

x, y = load("train.csv")
xt, yt = load("test.csv")
mu, sd = x.mean(dim=0), x.std(dim=0) + 1e-6       # training statistics only
x, y = shuffle(((x - mu) / sd, y), seed=0)
xv, yv, xs, ys = x[:100], y[:100], x[100:], y[100:]       # no validation file: hold out training rows
m = Net(seed=0)
opt = adam(m, lr=0.01)
best, best_m = -1.0, copy(m)                      # copy(m): a snapshot that further training does not change
for e in range(30):
    for xb, yb in batches((xs, ys), size=32, seed=e):
        loss = step(opt, cross_entropy(m(xb), yb))        # zero_grad, backward, step; a float
    acc = accuracy(m(xv), yv)                             # a float; eval mode and no_grad are automatic
    if acc > best: best, best_m = acc, copy(m)
print(f"val={best:.4f} test={accuracy(best_m((xt - mu) / sd), yt):.4f}")
```
```python
V = 50
model Bag:                                        # any forward; no __init__, no super
    emb: Embedding(V -> 32)
    out: Linear(32 -> 8)
    def forward(self, ids):
        return self.out(self.emb(ids).mean(dim=1))
model Dec = Linear(8 -> 8)

ids = randint([256, 12], 0, V, seed=0)            # whatever is random takes seed=
bag, dec = Bag(seed=1), Dec(seed=2)
opt = adam([bag, dec], lr=0.01)                   # trains both; a model no optimizer holds stays as it is
for e in range(20):
    for b in batches(ids, size=64, seed=e):       # the last partial batch is dropped
        loss = step(opt, mse(dec(bag(b)), tanh(bag(b))))
save_model(bag, "bag.pt")
bag2 = load_model(Bag, "bag.pt")
print(f"{mse(bag2(ids), bag(ids)):.4f}")
```
Every other tensor function and method is PyTorch's under its own name, without `torch.` or `F.`: `x.reshape(-1)`, `x.max(dim=1)`, `stack(xs)`, `one_hot(y, 4)`.
The choice of epoch or settings never uses test data, nor the accuracy on rows the model trains on.
Layers: Linear(i -> o) Conv2d(i -> o, k=3, stride=1, pad=0) MaxPool2d(k) Embedding(v -> d) LayerNorm(d) Dropout(p). Optimizers: adam adamw sgd. Losses: cross_entropy mse. Text: read_file(path).
