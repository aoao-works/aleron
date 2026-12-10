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
    "max": ([("x", "pos"), ("dim", "kwopt"), ("key", "kwopt")], "max(x: Tensor[d, ...S], dim=k?) -> Tensor[d] (or S without dim k)", None),
    "min": ([("x", "pos"), ("dim", "kwopt"), ("key", "kwopt")], "min(x: Tensor[d, ...S], dim=k?) -> Tensor[d] (or S without dim k)", None),
    "argmax": ([("x", "pos"), ("dim", "kw")], "argmax(x: Tensor[d, ...S], dim=k) -> Tensor[i64, S without dim k]", None),
    # shape
    "flatten": ([("x", "pos")], "flatten(x: Tensor[d, B, ...R]) -> Tensor[d, B, prod(R)]", None),
    "unsqueeze": ([("x", "pos"), ("dim", "pos")], "unsqueeze(x: Tensor[d, ...S], dim: static Int) -> a size-1 dim inserted at dim", None),
    "reshape": ([("x", "pos"), ("shape", "pos")], "reshape(x: Tensor[d, ...S], shape: [dims]) -> Tensor[d, shape] (same element count)", None),
    "transpose": ([("x", "pos"), ("a", "pos"), ("b", "pos")], "transpose(x: Tensor[d, ...S], a: static Int, b: static Int) -> Tensor (dims a and b swapped)", None),
    "concat": ([("xs", "pos"), ("dim", "kw")],
               "concat([a, b, ...], dim=k) -> Tensor (sizes add up along dim k; every other dim must be equal)", None),
    "cast": ([("x", "pos"), ("dtype", "pos")], "cast(x: Tensor[d, ...S], dtype) -> Tensor[dtype, ...S]", None),
    "tensor": ([("x", "pos"), ("dtype", "opt")], "tensor(x: List[Int | Float], dtype?) -> Tensor   (a list of lists: one row each)", None),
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
                 "read_csv(path: Str, cols=K, header=Bool?) -> Result[Tensor[f32, ?, K], Str]   (numeric CSV; ? = row count; a first line without numbers is a header; "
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
    "sgd": ([("model", "pos"), ("lr", "kw"), ("momentum", "kwopt"), ("weight_decay", "kwopt")],
            "sgd(model: M, lr=Float, momentum=0.0, weight_decay=0.0) -> Optim[M]", None),
    "adam": ([("model", "pos"), ("lr", "kwopt"), ("weight_decay", "kwopt")],
             "adam(model: M, lr=0.001, weight_decay=0.0) -> Optim[M]", None),
    "adamw": ([("model", "pos"), ("lr", "kwopt"), ("weight_decay", "kwopt")],
              "adamw(model: M, lr=0.001, weight_decay=0.01) -> Optim[M]", None),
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
    "len": ([("xs", "pos")], "len(xs: List[T] | Dict[K, V] | Str) -> Int   (rows(x) for a tensor)", None),
    "sorted": ([("xs", "pos"), ("key", "kwopt"), ("reverse", "kwopt")],
               "sorted(xs: List[T], key=lambda x: e, reverse=false) -> List[T]   (Int, Float, Str, Bool, or tuples of these: item by item)", None),
    "reversed": ([("xs", "pos")], "reversed(xs: List[T] | Str) -> same type", None),
    "enumerate": ([("xs", "pos")], "enumerate(xs: List[T]) -> List[(Int, T)]   (for (i, x) in enumerate(xs))", None),
    "zip": ([("a", "pos"), ("b", "pos")], "zip(a: List[A], b: List[B]) -> List[(A, B)]   (as long as the shorter one)", None),
    "items": ([("d", "pos")], "items(d: Dict[K, V]) -> List[(K, V)]   (for (k, v) in items(d))", None),
    # dicts (keys Int, Str or Bool; values of one type; every update returns a new dict, as push does)
    "dict": ([("pairs", "pos")], "dict(pairs: List[(K, V)]) -> Dict[K, V]   ({k: v, ...}; {k: v for x in xs})", None),
    "any": ([("xs", "pos")], "any(xs: List[Bool]) -> Bool   (any(x > 0 for x in xs))", None),
    "all": ([("xs", "pos")], "all(xs: List[Bool]) -> Bool", None),
    "dict_new": ([], "dict_new() -> Dict[K, V]   (`var d = dict_new()`: K and V come from the first dict_put)", None),
    "dict_put": ([("d", "pos"), ("k", "pos"), ("v", "pos")],
                 "dict_put(d: Dict[K, V], k: K, v: V) -> Dict[K, V]   (a new dict with k set to v: d = dict_put(d, k, v))", None),
    "dict_get": ([("d", "pos"), ("k", "pos"), ("default", "opt")],
                 "dict_get(d: Dict[K, V], k: K) -> Result[V, Str]   (err when k is missing)   "
                 "dict_get(d, k, default) -> V", None),
    "dict_has": ([("d", "pos"), ("k", "pos")], "dict_has(d: Dict[K, V], k: K) -> Bool", None),
    "dict_remove": ([("d", "pos"), ("k", "pos")],
                    "dict_remove(d: Dict[K, V], k: K) -> Dict[K, V]   (a new dict without k)", None),
    "dict_keys": ([("d", "pos")], "dict_keys(d: Dict[K, V]) -> List[K]   (in insertion order)", None),
    "dict_values": ([("d", "pos")], "dict_values(d: Dict[K, V]) -> List[V]   (in insertion order)", None),
    # text
    "str_split": ([("s", "pos"), ("sep", "pos")], "str_split(s: Str, sep: Str) -> List[Str]", None),
    "str_join": ([("xs", "pos"), ("sep", "pos")], "str_join(xs: List[Str], sep: Str) -> Str", None),
    "str_trim": ([("s", "pos")], "str_trim(s: Str) -> Str   (whitespace removed at both ends)", None),
    "str_lower": ([("s", "pos")], "str_lower(s: Str) -> Str", None),
    "str_upper": ([("s", "pos")], "str_upper(s: Str) -> Str", None),
    "str_contains": ([("s", "pos"), ("sub", "pos")], "str_contains(s: Str, sub: Str) -> Bool", None),
    "str_starts_with": ([("s", "pos"), ("prefix", "pos")], "str_starts_with(s: Str, prefix: Str) -> Bool", None),
    "str_ends_with": ([("s", "pos"), ("suffix", "pos")], "str_ends_with(s: Str, suffix: Str) -> Bool", None),
    "str_replace": ([("s", "pos"), ("old", "pos"), ("new", "pos")],
                    "str_replace(s: Str, old: Str, new: Str) -> Str   (every occurrence)", None),
    "str_find": ([("s", "pos"), ("sub", "pos")], "str_find(s: Str, sub: Str) -> Int   (-1 when absent)", None),
    "str_slice": ([("s", "pos"), ("start", "pos"), ("end", "pos")],
                  "str_slice(s: Str, start: Int, end: Int) -> Str   (characters start..end-1, clamped to the string)", None),
    "str_is_digit": ([("s", "pos")], "str_is_digit(s: Str) -> Bool   (every character 0-9, at least one)", None),
    "str_is_alpha": ([("s", "pos")], "str_is_alpha(s: Str) -> Bool   (every character a letter, at least one)", None),
    "ord": ([("s", "pos")], "ord(s: Str) -> Int   (the code of a one-character string)", None),
    "chr": ([("n", "pos")], "chr(n: Int) -> Str", None),
    "str_lines": ([("s", "pos")], "str_lines(s: Str) -> List[Str]   (split at line breaks)", None),
    "parse_int": ([("s", "pos")], "parse_int(s: Str) -> Result[Int, Str]", None),
    "parse_float": ([("s", "pos")], "parse_float(s: Str) -> Result[Float, Str]", None),
    # scalars and strings
    "str": ([("x", "pos")], "str(x: Any) -> Str", None),
    "format": ([("x", "pos"), ("spec", "pos")], 'format(x: Int | Float | Str, spec) -> Str   (what "{x:.3f}" does)', None),
    "floor": ([("x", "pos")], "floor(x: Float) -> Int", None),
    "ceil": ([("x", "pos")], "ceil(x: Float) -> Int", None),
    "sin": ([("x", "pos")], "sin(x: Float) -> Float", None),
    "cos": ([("x", "pos")], "cos(x: Float) -> Float", None),
    "assert": ([("cond", "pos"), ("msg", "opt")],
               "assert(cond: Bool, msg: Str) -> Unit   (stops the program with msg when cond is false)", None),
    "int": ([("x", "pos")], "int(x: Int | Float) -> Int   (int(s: Str) -> Result[Int, Str])", None),
    "round_to": ([("x", "pos"), ("n", "pos")], "round_to(x: Float, n: Int) -> Float   (Python's round(x, n))", None),
    "float": ([("x", "pos")], "float(x: Int | Float) -> Float   (float(s: Str) -> Result[Float, Str])", None),
    "print": (None, "print(args...) -> Unit", "io"),
    "print_text": ([("text", "pos")], "print_text(text: Str) -> Unit   (print(text, end=\"\"))", "io"),
    "print_error": ([("text", "pos")], "print_error(text: Str) -> Unit   (print(text, file=sys.stderr))", "io"),
    "default_dict": ([("kind", "pos")], "defaultdict(int | float | str | bool | list | dict | set) -> Dict[K, V]", None),
    "repr": ([("x", "pos")], "repr(x) -> Str", None),
    "zip_star": ([("xs", "pos")], "zip(*xs): the columns of rows", None),
    "isinstance": ([("x", "pos"), ("kind", "pos")], "isinstance(x, int | float | str | list | dict | tuple) -> Bool", None),
    "counter": ([("xs", "pos")], "Counter(xs: List[T] | Str) -> Dict[T, Int]", None),
    "re_findall": ([("pattern", "pos"), ("s", "pos")], "re.findall(pattern, s) -> List[Str]", None),
    "re_match": ([("pattern", "pos"), ("s", "pos"), ("pos", "opt")], "re.match(pattern, s) -> List[Str] (the groups) or None", None),
    "re_fullmatch": ([("pattern", "pos"), ("s", "pos")], "re.fullmatch(pattern, s)", None),
    "re_search": ([("pattern", "pos"), ("s", "pos")], "re.search(pattern, s)", None),
    "re_finditer": ([("pattern", "pos"), ("s", "pos")], "re.finditer(pattern, s)", None),
    "re_start": ([("m", "pos")], "m.start()", None),
    "re_end": ([("m", "pos")], "m.end()", None),
    "re_span": ([("m", "pos")], "m.span()", None),
    "re_sub": ([("pattern", "pos"), ("to", "pos"), ("s", "pos")], "re.sub(pattern, to, s) -> Str", None),
    "re_split": ([("pattern", "pos"), ("s", "pos")], "re.split(pattern, s) -> List[Str]", None),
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
