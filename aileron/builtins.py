"""Builtin function specs. Param kinds: pos (required), opt (optional), kw (required keyword), kwopt."""

# name: (params or None for variadic, signature doc, effect or None)
BUILTINS: dict[str, tuple] = {
    # elementwise
    "relu": ([("x", "pos")], "relu(x: Tensor[float, ...S]) -> Tensor[float, ...S]", None),
    "gelu": ([("x", "pos")], "gelu(x: Tensor[float, ...S]) -> Tensor[float, ...S]", None),
    "sigmoid": ([("x", "pos")], "sigmoid(x: Tensor[float, ...S]) -> Tensor[float, ...S]", None),
    "tanh": ([("x", "pos")], "tanh(x: Tensor[float, ...S]) -> Tensor[float, ...S]", None),
    "exp": ([("x", "pos")], "exp(x: Tensor[float, ...S]) -> Tensor[float, ...S]   (exp(n) of an Int or Float -> Float)", None),
    "log": ([("x", "pos")], "log(x: Tensor[float, ...S]) -> Tensor[float, ...S]   (log(n) of an Int or Float -> Float)", None),
    "sqrt": ([("x", "pos")], "sqrt(x: Tensor[float, ...S]) -> Tensor[float, ...S]   (sqrt(n) of an Int or Float -> Float)", None),
    "abs": ([("x", "pos")], "abs(x: Tensor[d, ...S]) -> Tensor[d, ...S]   (abs(n) of an Int or Float -> the same kind)", None),
    "round": ([("x", "pos")], "round(x: Tensor[d, ...S]) -> Tensor[d, ...S]   (halves go to the even number, like torch.round and Python's round; round(n) of an Int or Float -> Float)", None),
    "softmax": ([("x", "pos"), ("dim", "kwopt")], "softmax(x: Tensor[float, ...S], dim=-1) -> Tensor[float, ...S]", None),
    "log_softmax": ([("x", "pos"), ("dim", "kwopt")], "log_softmax(x: Tensor[float, ...S], dim=-1) -> Tensor[float, ...S]", None),
    # reductions
    "sum": ([("x", "pos"), ("dim", "kwopt")], "sum(x: Tensor[d, ...S], dim=k?) -> Tensor[d] (or S without dim k)", None),
    "mean": ([("x", "pos"), ("dim", "kwopt")], "mean(x: Tensor[float, ...S], dim=k?) -> Tensor[float] (or S without dim k)", None),
    "std": ([("x", "pos"), ("dim", "kwopt"), ("sample", "kwopt")], "std(x: Tensor[float, ...S], dim=k?, sample=false) -> Tensor[float] (or S without dim k)   (population std sqrt(mean((x - mean)^2)); sample=true divides by n - 1, as torch's x.std())", None),
    "max": ([("x", "pos"), ("dim", "kwopt")], "max(x: Tensor[d, ...S], dim=k?) -> Tensor[d] (or S without dim k)", None),
    "min": ([("x", "pos"), ("dim", "kwopt")], "min(x: Tensor[d, ...S], dim=k?) -> Tensor[d] (or S without dim k)", None),
    "argmax": ([("x", "pos"), ("dim", "kw")], "argmax(x: Tensor[d, ...S], dim=k) -> Tensor[i64, S without dim k]", None),
    # shape
    "flatten": ([("x", "pos")], "flatten(x: Tensor[d, B, ...R]) -> Tensor[d, B, prod(R)]", None),
    "unsqueeze": ([("x", "pos"), ("dim", "pos")], "unsqueeze(x: Tensor[d, ...S], dim: static Int) -> a size-1 dim inserted at dim", None),
    "reshape": ([("x", "pos"), ("shape", "pos")], "reshape(x: Tensor[d, ...S], shape: [dims]) -> Tensor[d, shape] (same element count)", None),
    "transpose": ([("x", "pos"), ("a", "pos"), ("b", "pos")], "transpose(x: Tensor[d, ...S], a: static Int, b: static Int) -> Tensor (dims a and b swapped)", None),
    "concat": ([("xs", "pos"), ("dim", "kw")],
               "concat([a, b, ...], dim=k) -> Tensor (sizes add up along dim k; every other dim must be equal)", None),
    "cast": ([("x", "pos"), ("dtype", "pos")], "cast(x: Tensor[d, ...S], dtype) -> Tensor[dtype, ...S]", None),
    "item": ([("x", "pos")], "item(x: Tensor[d]) -> Float | Int | Bool   (rank 0 only)", None),
    "shape": ([("x", "pos")], "shape(x: Tensor) -> Str", None),
    # rows and datasets
    "size": ([("x", "pos"), ("dim", "pos")], "size(x: Tensor, dim: static Int) -> Int   (x.shape[dim]; usable as that dim)", None),
    "rows": ([("x", "pos")], "rows(x: Tensor[d, R, ...]) -> Int   (usable as the dim R: `let n = rows(x)`)", None),
    "col": ([("x", "pos"), ("k", "pos")], "col(x: Tensor[d, R, C], k: static Int) -> Tensor[d, R]", None),
    "cols": ([("x", "pos"), ("start", "pos"), ("end", "pos")],
             "cols(x: Tensor[d, R, C], start: static Int, end: static Int) -> Tensor[d, R, end-start]", None),
    "take": ([("x", "pos"), ("idx", "pos")], "take(x: Tensor[d, R, ...S], idx: Tensor[i64, M]) -> Tensor[d, M, ...S]   (rows by index)", None),
    "randperm": ([("n", "pos"), ("seed", "kw")], "randperm(n: Int, seed=Int) -> Tensor[i64, n]   (a shuffled 0..n-1)", None),
    "select": ([("x", "pos"), ("mask", "pos")],
               "select(x: Tensor[d, R, ...S], mask: Tensor[bool, R]) -> Tensor[d, ?, ...S]   (the rows where mask is true)", None),
    "arange": ([("n", "pos")], "arange(n: Int) -> Tensor[i64, n]   (0, 1, ..., n-1)", None),
    "shuffle": ([("data", "pos"), ("seed", "kw")],
                "shuffle(x, seed=Int) / shuffle((x, y), seed=Int) -> same type   (rows of every tensor in one random order)", None),
    "batches": ([("data", "pos"), ("size", "kw"), ("seed", "kwopt")],
                "for (xb, yb) in batches((x, y), size=K, seed=Int) { ... }   (loop header only: minibatches of K rows; "
                "seed= shuffles all tensors with one permutation; the last partial batch is dropped)", None),
    "read_csv": ([("path", "pos"), ("cols", "kwopt"), ("header", "kwopt")],
                 "read_csv(path: Str, cols=K, header=false) -> Result[Tensor[f32, ?, K], Str]   (numeric CSV; ? = row count; "
                 "without cols the column count is read from the file: Tensor[f32, ?, ?], checked when it runs)", "fs"),
    # creation (randomness is pure: seed is required)
    "randn": ([("shape", "pos"), ("seed", "kw")], "randn(shape: [dims], seed=Int) -> Tensor[f32, shape]", None),
    "randint": ([("shape", "pos"), ("low", "pos"), ("high", "pos"), ("seed", "kw")],
                "randint(shape: [dims], low: Int, high: Int, seed=Int) -> Tensor[i64, shape]", None),
    "zeros": ([("shape", "pos"), ("dtype", "kwopt")], "zeros(shape: [dims], dtype=f32) -> Tensor[dtype, shape]", None),
    "ones": ([("shape", "pos"), ("dtype", "kwopt")], "ones(shape: [dims], dtype=f32) -> Tensor[dtype, shape]", None),
    # losses and metrics
    "cross_entropy": ([("logits", "pos"), ("target", "pos")], "cross_entropy(logits: Tensor[float, N, C], target: Tensor[i64, N]) -> Tensor[float]", None),
    "mse": ([("a", "pos"), ("b", "pos")], "mse(a: Tensor[float, ...S], b: Tensor[float, ...S]) -> Tensor[float]", None),
    "accuracy": ([("logits", "pos"), ("target", "pos")], "accuracy(logits: Tensor[float, N, C], target: Tensor[i64, N]) -> Float", None),
    # training
    "sgd": ([("model", "pos"), ("lr", "kw")], "sgd(model: M, lr=Float) -> Optim[M]", None),
    "adam": ([("model", "pos"), ("lr", "kw")], "adam(model: M, lr=Float) -> Optim[M]", None),
    "copy": ([("model", "pos")], "copy(model: M) -> M   (a snapshot of the weights; later training of model does not change it)", None),
    "save_model": ([("model", "pos"), ("path", "pos")],
                   "save_model(model: M, path: Str) -> Result[Unit, Str]   (weights as .npz in PyTorch state_dict layout)", "fs"),
    "load_model": ([("model", "pos"), ("path", "pos")],
                   "load_model(M, path: Str) -> Result[M, Str]   (M is the model's name; every weight's name and shape is checked)", "fs"),
    "step": ([("opt", "pos"), ("loss", "pos")], "step(opt: Optim[M], loss: Tensor[float]) -> Float   (zero_grad, backward, update; returns loss)", "train"),
    # lists
    "push": ([("xs", "pos"), ("x", "pos")],
             "push(xs: List[T], x: T) -> List[T]   (a new list with x at the end: h = push(h, acc); `var h = []` "
             "takes its item type from the first push; xs[i], xs[a..b], len(xs), for x in xs, max/min/sum/mean(xs))", None),
    "len": ([("xs", "pos")], "len(xs: List[T]) -> Int   (rows(x) for a tensor)", None),
    # scalars and strings
    "str": ([("x", "pos")], "str(x: Any) -> Str", None),
    "int": ([("x", "pos")], "int(x: Int | Float) -> Int", None),
    "float": ([("x", "pos")], "float(x: Int | Float) -> Float", None),
    "print": (None, "print(args...) -> Unit", "io"),
    # results
    "ok": ([("value", "pos")], "ok(value: T) -> Result[T, E]", None),
    "err": ([("error", "pos")], "err(error: E) -> Result[T, E]", None),
    # outside world
    "http_get": ([("url", "pos")], 'http_get(url: Str) -> Result[Str, Str]   (host must be declared: net("host"))', "net"),
    "read_file": ([("path", "pos")], "read_file(path: Str) -> Result[Str, Str]", "fs"),
    "write_file": ([("path", "pos"), ("text", "pos")], "write_file(path: Str, text: Str) -> Result[Unit, Str]", "fs"),
}

LAYERS: dict[str, tuple] = {
    # kind: (number of sizes, written with ->, options {name: default or None if required}, doc)
    "Linear": (2, True, {}, "Linear(in -> out): [..., in] -> [..., out]"),
    "Conv2d": (2, True, {"k": None, "stride": 1, "pad": 0},
               "Conv2d(in -> out, k=K, stride=1, pad=0): [N, in, H, W] -> [N, out, (H+2*pad-K)/stride+1, ...]"),
    "MaxPool2d": (1, False, {}, "MaxPool2d(k): [N, C, H, W] -> [N, C, H/k, W/k] (exact division)"),
    "Embedding": (2, True, {}, "Embedding(vocab -> dim): Tensor[i64, ...S] -> Tensor[f32, ...S, dim]"),
    "LayerNorm": (1, False, {}, "LayerNorm(dim): [..., dim] -> [..., dim]"),
    "Dropout": (1, False, {}, "Dropout(p): [...S] -> [...S]; zeroes a fraction p (0 <= p < 1) while training only (off automatically in evaluation)"),
}

EFFECTS = ("io", "fs", "train", "net")


def layer_params(kind: str, args: tuple, kw: dict) -> int:
    if kind == "Linear":
        return args[0] * args[1] + args[1]
    if kind == "Conv2d":
        return args[1] * args[0] * kw["k"] * kw["k"] + args[1]
    if kind == "Embedding":
        return args[0] * args[1]
    if kind == "LayerNorm":
        return 2 * args[0]
    return 0
