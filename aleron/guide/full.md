# Aleron (for AI authors)

Statically checked ML language; ops behave as in PyTorch (layers act on the last dim, `@` batches over leading dims).
**How to work:** write the whole program at once, modeled on the example below, then run `aleron check f.ale`. It reports every shape/dtype/effect/data-flow mistake with a `fix:` line: apply it and check again. Do not trace shapes or rules in your head, and do not read the topics at the end in advance: when unsure, write it and check. `aleron run f.ale` runs.

## A complete program
```aleron
const N_FEAT = 6                     // top-level constants: values, type dims, layer sizes
const BATCH = 32

model MLP {                          // parameters live in models
  fc1: Linear(N_FEAT -> 64)
  fc2: Linear(64 -> 4)
  fn forward(self, x) {              // `m(x)` runs forward; no types needed: each call is checked with its arguments' shapes
    x |> self.fc1 |> relu |> self.fc2  // last expression is the value
  }
}

fn split(d) {
  (cols(d, 0, N_FEAT), cast(col(d, N_FEAT), i64))   // a tuple; cols end-exclusive
}

fn train_epoch(m, opt, x, y, seed) {
  for (xb, yb) in batches((x, y), size=BATCH, seed=seed) {   // shuffled together; xb: [BATCH, N_FEAT]
    step(opt, cross_entropy(m(xb), yb))
  }
}

fn main() {                          // entry point: no params
  let (x, y) = split(read_csv("train.csv", cols=7, header=true)?)   // `?`: return err early
  let (xv, yv) = split(read_csv("val.csv", cols=7, header=true)?)
  let (xt, yt) = split(read_csv("test.csv", cols=7, header=true)?)
  let mu = mean(x, dim=0)                                          // training statistics only
  let sd = std(x, dim=0) + 0.000001
  let m = MLP(seed=0)                                              // models need seed=
  let opt = adam(m, lr=0.01)
  var best = -1.0
  var best_m = copy(m)                                             // weight snapshot
  for e in 0..30 {
    train_epoch(m, opt, (x - mu) / sd, y, e)
    let acc = accuracy(m((xv - mu) / sd), yv)
    print("epoch={e} val_acc={acc}")
    if acc > best {
      best = acc
      best_m = copy(m)
    }
  }
  print("test_acc={accuracy(best_m((xt - mu) / sd), yt)}")
}
```

## Rules that differ from Python
- No implicit conversions: `2.0` for a Float, `float(i)`, `int(f)`, `cast(x, f32)`. No shadowing (one name, one meaning per fn); `var` for what changes.
- `if`/`match` are expressions; as statements a branch may assign a `var` or `break`. Loops: `for i in 0..n` (n excluded; bounds may be expressions), `for lr in [0.1, 0.01]`, `for (xb, yb) in batches(...)`. Tuples: `(a, b)`, `let (a, b) = t` (no `t.0`). Lists: `var h = []`, `h = push(h, (acc, lr))`, `h[i]`, `h[1:]`, `len(h)`, `max(h)`, `for r in h`.
- Failures are values: `read_csv`, `load_model`, ... return `Result`; `r?` returns the err from the fn (from `main`: prints `error: <msg>`, exit 1). Do not drop a Result.
- Models are PyTorch modules: fields are layers or other models (`b1: Block`), fns inside take `self` (`self.attn(x)` calls one), `forward` makes the model callable (`m.b1(h)`, `h |> m.b1`). Create with `M(seed=0)`. Top-level fns take and return anything (models, optimizers, tuples). A size known only at run time is a model parameter: `model Bag(vocab: Int) { emb: Embedding(vocab -> 32) }`, `Bag(vocab=v, seed=0)`.
- PyTorch spellings work: `x.mean(dim=0)`, `x.reshape([-1, 16]).transpose(1, 2)` (`x.f(a)` is `f(x, a)` for any builtin or fn), slices `x[:480]`, `x[480:]`, `x[:, 0:4]`. Write tensor code as in PyTorch.
- Random functions need `seed=`. `"loss={l}"` interpolates. `x |> f(a)` is `f(x, a)`.
- Test data (a path containing `test` or `holdout`) may be evaluated anywhere, but never trained on, used for normalization statistics, or used to choose an epoch or setting (E0601-E0603). Choosing needs rows the model never trains on; no validation file: `let sh = shuffle(d, seed=0)`, `tr = sh[:640]`, `va = sh[640:]`, normalize with `tr`.

## Builtins
```
relu gelu sigmoid tanh exp log sqrt abs (x)   softmax log_softmax (x, dim=-1)
sum mean std max min (x, dim=k?)   argmax(x, dim=k)        // dim k removed; no dim: rank 0
flatten(x)  reshape(x, [dims])  (one dim may be -1)  transpose(x, a, b)  concat([a, b], dim=k)  cast(x, f32)  item(x)  shape(x)
randn([dims], seed=)  randint([dims], low, high, seed=)  zeros([dims])  ones([dims])
cross_entropy(logits, target_i64)  mse(a, b)  accuracy(logits, target) -> Float
adam(m, lr=)  sgd(m, lr=)  step(opt, loss) -> Float  copy(m)
save_model(m, path) -> Result[Unit, Str]  load_model(M, path) -> Result[M, Str]
read_csv(path, cols=K, header=false) -> Result[Tensor[f32, ?, K], Str]   rows(x)  col(x, k)  cols(x, a, b)
x[a:b]  x[:, i]  x[:, :, a:b]  x[k:]  take(x, idx)  randperm(n, seed=)  shuffle((x, y), seed=)
push(xs, x) -> List  len(xs)  max min sum mean (xs)   // lists: one item type, taken from the first push
print(...)  str int float  ok err  read_file(p) / write_file(p, s) / http_get(url) -> Result
dict_new() dict_put(d, k, v) -> Dict  dict_get(d, k) -> Result  dict_has dict_remove dict_keys dict_values  len(d)
str_split(s, sep) str_join(xs, sep) str_trim str_lower str_upper str_contains str_starts_with str_ends_with
str_replace(s, old, new) str_find str_slice(s, a, b) str_lines  len(s)  parse_int(s) / parse_float(s) -> Result
```
Layers: `Linear(i -> o)`, `Conv2d(i -> o, k=3, stride=1, pad=0)`, `MaxPool2d(k)`, `Embedding(v -> d)`, `LayerNorm(d)`, `Dropout(p)`.

## Topics: `aleron guide <topic>...`, only when the checker points you there
`types` `syntax` `effects` `dataflow` `layers` `builtins` (every shape rule) `extern` (call Python: text, images, other formats) `files` (several .ale files) `api` (typed HTTP) `python` (PyTorch → Aleron dictionary)

## Data types and loops beyond ML
- `struct Point { x: Float, y: Float }`: create with `Point(x=1.0, y=2.0)` (every field, by name), read `p.x`. Fields can be any type. Fields whose rows must match share a named size: `struct Data { x: Tensor[f32, ?N, 4], y: Tensor[i64, ?N] }`.
- `enum Shape { Circle(Float), Rect(Float, Float), Empty }`: create with `Shape.Circle(1.0)`, `Shape.Empty`; read with `match s { Circle(r) => ..., Rect(w, h) => ..., Empty => ... }` (every variant, or `_`).
- `Dict[K, V]` (K is Int, Str or Bool): `var d = dict_new()`, `d = dict_put(d, k, v)` (returns a new dict, as `push` does), `dict_get(d, k)?`.
- `while cond { ... }` loops while `cond` is true; `break` leaves it.

Not available: classes with methods outside `model`, closures (use `extern` Python).
