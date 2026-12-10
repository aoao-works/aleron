"""Tensor operations that Aleron has no builtin for: PyTorch's own, called by PyTorch's name (`x.permute(1, 0)`,
`clamp(x, 0, 1)`, `one_hot(y, 10)`).

Their shapes are found by PyTorch itself: the operation is tried on tensors without data (the "meta" device) before
the program runs. A dimension whose size only a run knows stands in as a large prime number, which is found again in
the shape of the result.
"""
from __future__ import annotations

METHODS = set("""
    abs acos all allclose amax amin any argmax argmin argsort asin atan bincount bmm bool ceil chunk clamp clip cos cosh
    cumprod cumsum diag diagonal diff div dot eq erf exp expand expand_as expm1 fill_diagonal flatten flip floor frac
    gather ge gt index_select inverse isfinite isinf isnan kron le log log10 log1p log2 logical_and logical_not
    logical_or logical_xor logsumexp lt masked_fill masked_select matmul max mean median min mm mul mv narrow ne neg
    nonzero norm numel outer permute pow prod reciprocal relu repeat repeat_interleave reshape roll round scatter sigmoid
    sign sin sinh softmax sort split sqrt square squeeze std sub sum swapaxes t take_along_dim tan tanh tile tolist
    topk trace transpose tril triu trunc type_as unbind unfold unflatten unique unsqueeze var view where zeros_like
    add log_softmax sub true_divide nan_to_num mode count_nonzero movedim ravel
""".split())
FUNCTIONS = METHODS - {"t", "view", "tolist", "bool", "expand", "repeat", "type_as", "numel"} | set("""
    adaptive_avg_pool2d adaptive_max_pool2d avg_pool2d max_pool2d interpolate pad normalize one_hot dropout elu selu silu
    leaky_relu relu6 mish softplus softmin hardtanh hardsigmoid hardswish glu celu logsigmoid softsign tanhshrink
    nll_loss binary_cross_entropy binary_cross_entropy_with_logits l1_loss smooth_l1_loss huber_loss kl_div mse_loss
    cosine_similarity pairwise_distance cdist cosine_embedding_loss margin_ranking_loss triplet_margin_loss
    einsum tensordot hstack vstack meshgrid maximum minimum bernoulli multinomial
    rand linspace full eye ones_like zeros_like full_like rand_like randn_like tril_indices triu_indices
    cross_entropy sum mean std max min zeros ones arange logspace
""".split())
# builtins of Aleron that PyTorch calls with more arguments
MORE = {"flatten", "sum", "mean", "std", "max", "min", "argmax", "arange", "cross_entropy", "softmax", "log_softmax", "round",
        "zeros", "ones"}
SEEDED = {"rand", "rand_like", "randn_like", "bernoulli", "multinomial"}
DTYPES = {"float32": "f32", "float64": "f64", "int64": "i64", "int32": "i32", "bool": "bool"}
PRIMES = (10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093, 10099, 10103)


class Unknown(Exception):
    """The shape cannot be found before the run."""


class Meta:
    """Tries an operation on tensors without data."""
    def __init__(self, fresh):
        self.fresh, self.dims, self.of = fresh, {}, {}
        self.guessed = False

    def size(self, d) -> int:
        """The size that stands for this dimension (a dims.Dim)."""
        if d.is_const():
            return d.value()
        self.guessed = True
        key = str(d)
        if key not in self.of:
            if len(self.of) == len(PRIMES):
                raise Unknown
            self.of[key] = PRIMES[len(self.of)]
            self.dims[self.of[key]] = d
        return self.of[key]

    def back(self, n: int):
        from .dims import Dim
        out, left = Dim.const(1), n
        for p, d in self.dims.items():
            while left and left % p == 0:
                out, left = out * d, left // p
        return self.fresh() if left > 5000 and self.dims else out * Dim.const(left)

    def tensor(self, dtype: str, dims):
        import torch
        kind = next(k for k, v in DTYPES.items() if v == dtype)
        return torch.empty([self.size(d) for d in dims], dtype=getattr(torch, kind), device="meta")

    def type_of(self, v):
        """The Aleron type of a result."""
        import torch
        from .types import BOOL, FLOAT, INT, ListT, TensorT, TupleT
        if isinstance(v, torch.Tensor):
            dtype = DTYPES.get(str(v.dtype).removeprefix("torch."))
            if dtype is None:
                raise Unknown
            return TensorT(dtype, tuple(self.back(n) for n in v.shape))
        if isinstance(v, tuple):
            return TupleT(tuple(self.type_of(x) for x in v))
        if isinstance(v, list) and v:
            return ListT(self.type_of(v[0]))
        for py, t in ((bool, BOOL), (int, INT), (float, FLOAT)):
            if type(v) is py:
                return t
        raise Unknown

    def call(self, name: str, args: list, kw: dict):
        """The type of `name(*args, **kw)`. Raises Unknown, or what PyTorch raises."""
        import warnings
        from . import backend_torch
        from .dims import Dim
        from .types import BOOL, FLOAT, INT, ListT, TensorT
        x = args[0] if args else None
        if name == "tolist":
            t = {"f32": FLOAT, "f64": FLOAT, "bool": BOOL}.get(DTYPES.get(str(x.dtype).removeprefix("torch.")), INT)
            for _ in x.shape:
                t = ListT(t)
            return t
        if name in ("unique", "bincount", "masked_select"):
            if len(args) > (2 if name == "masked_select" else 1) or kw:
                raise Unknown
            t = self.type_of(x)
            return TensorT("i64" if name == "bincount" else t.dtype, (self.fresh(),))
        if name == "nonzero":
            return TensorT("i64", (self.fresh(), Dim.const(len(x.shape))))
        if name == "one_hot" and len(args) == 2 and isinstance(args[1], int):
            return TensorT("i64", (*self.type_of(x).dims, Dim.const(args[1])))
        kw = {k: v for k, v in kw.items() if k != "seed"}
        if name in ("multinomial", "bernoulli"):
            return self.type_of(x) if name == "bernoulli" else TensorT("i64", (*self.type_of(x).dims[:-1], Dim.const(args[1])))
        if name in ("rand", "full", "linspace", "eye", "arange", "zeros", "ones", "logspace", "tril_indices", "triu_indices"):
            kw["device"] = "meta"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.type_of(backend_torch.torch_op(name, *args, **kw))
