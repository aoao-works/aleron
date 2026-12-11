# Aleron (for AI authors)

**Write plain Python, minus imports, classes and training boilerplate.** Functions, loops, comprehensions, f-string formats, slices, `sorted(key=...)`, `enumerate`, `zip`, sets, and the str, list and dict methods work and print as in Python. Never wonder whether something exists: write it as in Python and run `aleron check f.ale`, which reports every mistake with a `fix:` line. No topic needs reading in advance.

Not as in Python:
- No import, class, `try`, `with open`, None, `global`, `print(end=)`. Data: `struct Item: name: Str, price: Float`, then `Item("tea", 2.5)`.
- What can fail gives a Result: `int("12x")`, `float("x")`, `read_file(p)`, `write_file(p, text)`, `http_get(url)`, `read_csv`. `?` takes the value and ends the program with the error (in a fn: returns the error; that fn then returns `ok(v)` or `err("why")`). Or match it:
- A fn gets copies: it cannot change its caller's list or dict; return the new one. Its last expression is its value (`return` works too).
- One name keeps one type, and a variable set on only some branches is unknown after them.
```aleron
def price(line):
    name, p = line.split(",")
    if name == "": return err("no name")
    ok((name, float(p)?))

total = 0.0
for line in read_file("menu.txt")?.splitlines():
    match price(line):
        ok((name, p)): total += p
        err(e): print(f"bad line: {e}")
print(f"{total:.2f}")
```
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
Layers: Linear(i -> o) Conv2d(i -> o, k=3, stride=1, pad=0) MaxPool2d(k) Embedding(v -> d) LayerNorm(d) Dropout(p). Optimizers: adam sgd. Losses: cross_entropy mse (`item(mse(a, b))` is a Float). Tensors, as in PyTorch: randn([2, 3], seed=0) randint([n], lo, hi, seed=0) concat([a, b], dim=1) reshape transpose flatten argmax sum mean cast(x, f32) item x.shape take(x, idx) save_model load_model.
Topics, only when the checker points there: `aleron guide` types syntax effects dataflow layers builtins extern files api python full
