# Aleron (for AI authors)

**Write Python / PyTorch, shorter**: the same blocks, comprehensions, f-strings, slices and methods, with no imports, classes or training boilerplate. `aleron check f.ale` reports every mistake with a `fix:` line: apply it, check again. `aleron run f.ale` runs. Do not trace shapes in your head or read the topics below in advance.

```aleron
model Net = Linear(6 -> 64) |> relu |> Dropout(0.1) |> Linear(64 -> 4)

def load(path):
    d = read_csv(path, cols=7, header=True)?      # numeric tensor; `?` ends with the error
    ok((d[:, :6], cast(d[:, 6], i64)))            # the last expression is the value

x, y = load("train.csv")?
xv, yv = load("val.csv")?
xt, yt = load("test.csv")?
mu, sd = mean(x, dim=0), std(x, dim=0) + 1e-6     # training statistics only
m = Net(seed=0)                                   # everything random takes seed=
opt = adam(m, lr=0.01)
best, best_m = -1.0, copy(m)
for e in range(30):
    for xb, yb in batches(((x - mu) / sd, y), size=32, seed=e):
        loss = step(opt, cross_entropy(m(xb), yb))        # zero_grad, backward, step
    acc = accuracy(m((xv - mu) / sd), yv)
    if acc > best: best, best_m = acc, copy(m)
print(f"val={best:.4f} test={accuracy(best_m((xt - mu) / sd), yt):.4f}")
```
Models that are not a pipeline (no `__init__`, no `super`):
```aleron
model Block:
    q, k, v: Linear(32 -> 32)
    ln: LayerNorm(32)
    def forward(self, h):
        a = softmax(self.q(h) @ transpose(self.k(h), 1, 2) / sqrt(32.0))
        h + self.ln(a @ self.v(h))
```
Beyond ML:
```aleron
struct Item: name: Str, price: Float              # Item("tea", 2.5), it.price
def total(items, tax=0.1): sum(i.price for i in items) * (1.0 + tax)
counts = {}
for w in read_file("words.txt")?.split(): counts[w] = counts.get(w, 0) + 1
for w, n in sorted(counts.items(), key=lambda t: (-t[1], t[0]))[:3]: print(w, n)
match int("12x"):                                 # int(Str), float(Str), read_file, write_file, http_get: ok or err
    ok(n): print(n)
    err(e): print(f"bad number: {e}")
```

## Not as in Python
- Int and Float do not mix: `2.0 * x`, `float(n) / 2.0`; two Ints divide with `//`. A condition is a Bool, or a List, Dict or Str (not empty); never an Int: `n != 0`. No None: use Result, `d.get(k, 0)`, a flag.
- A value has one owner: `b = a` copies, and a fn cannot change its caller's list; return the new one.
- A variable set on only some branches is unknown after them; one name keeps one type.
- `ok(v)` / `err("why")` and `?` instead of exceptions; `assert c, "why"`. `enum Shape { Circle(Float), Empty }` with `match`.
- No import, class, try, set (use a Dict), nested fn, `print(end=)`. Files: the working folder only.
- Test data (a path with `test`) is never trained on, normalized with its own statistics, or used to choose.

Layers: Linear(i -> o) Conv2d(i -> o, k=3, stride=1, pad=0) MaxPool2d(k) Embedding(v -> d) LayerNorm(d) Dropout(p). Optimizers: adam sgd. Losses: cross_entropy mse. Tensors: randn([2, 3], seed=0) randint([n], lo, hi, seed=0) concat reshape transpose flatten cast(x, f32) item rows(x) take(x, idx) shuffle((x, y), seed=0) save_model load_model.
Topics, only when the checker points there: `aleron guide` types syntax effects dataflow layers builtins extern files api python full
