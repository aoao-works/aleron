# Every builtin with its shape rule

```
relu gelu sigmoid tanh exp log sqrt abs round (x)     softmax log_softmax (x, dim=-1)
sqrt exp log (n) of an Int or Float -> Float     // sqrt(float(d)) for scaling
sum mean std max min (x, dim=k?)  argmax(x, dim=k) -> i64    // dim k removed; no dim -> rank 0
std(x, dim=k?, sample=true)                                  // divide by n - 1 (torch's x.std()); default: population (numpy's)
// dim= may name a dim symbol: mean(h, dim=T) for h: [B, T, D] (prefer this)
flatten(x) [B, ...R] -> [B, prod(R)]    reshape(x, [dims]) (also after transpose; one dim may be -1: inferred when it divides exactly)   transpose(x, a, b) (axes count from 0, batch included)   cast(x, f32)
concat([a, b, ...], dim=k)              // any number of tensors; [B, 32] and [B, 16] -> [B, 48] with dim=1
item(x) -> Float|Int|Bool (rank 0)      shape(x) -> Str "[256, 4]"
randn([dims], seed=Int)  randint([dims], low, high, seed=Int)  zeros([dims], dtype=f32)  ones(...)
cross_entropy(logits [N,C], target i64 [N]) -> Tensor[f32]   mse(a, b) -> Tensor[f32]   accuracy(logits, target) -> Float
sgd(m, lr=Float)  adam(m, lr=Float)  step(opt, loss) -> Float   // zero_grad+backward+update of that model only (freeze = no optimizer); uses {train}
copy(m) -> M                            // weight snapshot (best model)
save_model(m, path) -> Result[Unit, Str]   load_model(MLP, path) -> Result[MLP, Str]   // .npz, PyTorch state_dict names/layout; uses {fs}
read_csv(path, cols=K, header=false) -> Result[Tensor[f32, ?, K], Str]   // numeric; K static (literal, constant, Int param); uses {fs}
read_csv(path, header=true) -> Result[Tensor[f32, ?, ?], Str]          // no cols: the count is read from the file; uses of the whole matrix are checked when it runs
                                        // err: "cannot read <path>: <reason>", "<path>:<line>: expected K columns, got J"
rows(x) -> Int                          // `let n = rows(x)`: n IS x's row dim, usable in shapes and slices
col(x, k) -> [R]   cols(x, a, b) -> [R, b-a]   // Ints known before running (literals, constants, `let`/loop Ints and + - * of them); b excluded
x[a:b]  x[:, i]  x[:, a:b]  x[k:]  x[i]   // rows; per-dim parts for any rank (`:` all, `a:b` slice, `k:` to the end, index drops the dim; unwritten trailing dims are kept): `img[:, 0:4, 4:8]`, [N,4,16][:, 1] -> [N,16]. Aileron's own spelling `a..b` / `..` means the same.
x.f(a, b)                               // method form of any builtin or fn: f(x, a, b), e.g. x.mean(dim=0).item()
take(x, idx)  randperm(n, seed=Int)     // rows by i64 index; a shuffled 0..n-1
select(x, mask) -> [?, ...]  arange(n) -> i64 [n]   // rows where a bool [R] mask holds (`select(x, folds != k)`; the same mask gives the same row count); 0..n-1
shuffle(x, seed=Int)  shuffle((x, y), seed=Int)   // rows of every tensor in one random order
for (xb, yb) in batches((x, y), size=K, seed=Int) { }   // minibatches of K rows (last partial one dropped); seed= shuffles all with one permutation; one tensor: `for xb in batches(x, size=K)`
print(args...) uses {io}   str int float ok err
http_get(url) -> Result[Str, Str]  uses {net("host")}   read_file(p) / write_file(p, text) -> Result  uses {fs}
```
An immutable Int (`let`, loop variable, Int parameter) is a dimension, so batch slices have static sizes. Out-of-range slices stop the program with a run-time error at the `.ail` line (with call path and hint); training stops at the first nan/inf loss.
