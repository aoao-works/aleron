"""Pure-numpy backend with a small reverse-mode autograd.

Used when PyTorch is unavailable. It implements exactly the operations the
Aleron builtins and layers need, so the checker's guarantees map onto it 1:1.
"""
from __future__ import annotations

import math

import numpy as np

NAME = "numpy"
f32, f64, i64, i32, bool_ = np.float32, np.float64, np.int64, np.int32, np.bool_


# ---------------------------------------------------------------- tensor + autograd
class Tensor:
    __slots__ = ("data", "grad", "parents", "back", "requires_grad")
    __array_priority__ = 100  # make numpy defer to our operators

    def __init__(self, data, parents=(), back=None, requires_grad=False):
        self.data = data
        self.grad = None
        self.parents = parents
        self.back = back
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={list(self.shape)}, dtype={self.data.dtype})"

    # operators
    def __add__(self, o): return _add(self, _wrap(o, self))
    def __radd__(self, o): return _add(_wrap(o, self), self)
    def __sub__(self, o): return _sub(self, _wrap(o, self))
    def __rsub__(self, o): return _sub(_wrap(o, self), self)
    def __mul__(self, o): return _mul(self, _wrap(o, self))
    def __rmul__(self, o): return _mul(_wrap(o, self), self)
    def __truediv__(self, o): return _div(self, _wrap(o, self))
    def __rtruediv__(self, o): return _div(_wrap(o, self), self)
    def __matmul__(self, o): return _matmul(self, o)
    def __neg__(self): return _op(-self.data, (self,), lambda g: (-g,))
    def __mod__(self, o): return Tensor(self.data % _wrap(o, self).data)
    def __eq__(self, o): return Tensor(self.data == _wrap(o, self).data)
    def __ne__(self, o): return Tensor(self.data != _wrap(o, self).data)
    def __lt__(self, o): return Tensor(self.data < _wrap(o, self).data)
    def __le__(self, o): return Tensor(self.data <= _wrap(o, self).data)
    def __gt__(self, o): return Tensor(self.data > _wrap(o, self).data)
    def __ge__(self, o): return Tensor(self.data >= _wrap(o, self).data)
    __hash__ = None


def _wrap(x, like: Tensor) -> Tensor:
    if isinstance(x, Tensor):
        return x
    return Tensor(np.asarray(x, dtype=like.data.dtype))


_GRAD = [True]   # False inside grad_off(): operations record no graph


class grad_off:
    def __enter__(self):
        self.prev, _GRAD[0] = _GRAD[0], False

    def __exit__(self, *exc):
        _GRAD[0] = self.prev


def _op(data, parents, back) -> Tensor:
    if _GRAD[0] and any(p.requires_grad for p in parents):
        return Tensor(data, parents, back, requires_grad=True)
    return Tensor(data)


def _unb(g, shape):
    """Sum a gradient back down to a broadcast input's shape."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def _add(a, b):
    return _op(a.data + b.data, (a, b), lambda g: (_unb(g, a.shape), _unb(g, b.shape)))


def _sub(a, b):
    return _op(a.data - b.data, (a, b), lambda g: (_unb(g, a.shape), _unb(-g, b.shape)))


def _mul(a, b):
    return _op(a.data * b.data, (a, b), lambda g: (_unb(g * b.data, a.shape), _unb(g * a.data, b.shape)))


def _div(a, b):
    if a.data.dtype.kind in "iu" and b.data.dtype.kind in "iu":
        return Tensor(a.data // b.data)
    return _op(a.data / b.data, (a, b),
               lambda g: (_unb(g / b.data, a.shape), _unb(-g * a.data / b.data ** 2, b.shape)))


def _matmul(a, b):
    def back(g):
        ga = g @ np.swapaxes(b.data, -1, -2)
        gb = np.swapaxes(a.data, -1, -2) @ g
        return _unb(ga, a.shape), _unb(gb, b.shape)
    return _op(a.data @ b.data, (a, b), back)


def backward(root: Tensor) -> None:
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        t, done = stack.pop()
        if done:
            order.append(t)
            continue
        if id(t) in seen:
            continue
        seen.add(id(t))
        stack.append((t, True))
        for p in t.parents:
            if p.requires_grad and id(p) not in seen:
                stack.append((p, False))
    grads = {id(root): np.ones_like(root.data)}
    for t in reversed(order):
        g = grads.pop(id(t), None)
        if g is None:
            continue
        if t.back is None:
            t.grad = g if t.grad is None else t.grad + g
            continue
        for p, pg in zip(t.parents, t.back(g)):
            if pg is not None and p.requires_grad:
                grads[id(p)] = grads[id(p)] + pg if id(p) in grads else pg


# ---------------------------------------------------------------- modules
class Module:
    def parameters(self):
        seen = set()
        for v in vars(self).values():
            items = v.parameters() if isinstance(v, Module) else ([v] if isinstance(v, Tensor) and v.requires_grad else [])
            for p in items:
                if id(p) not in seen:
                    seen.add(id(p))
                    yield p


class Model(Module):
    pass


_INIT = [np.random.default_rng(0)]


def new_model(cls, seed: int, **sizes):
    _INIT[0] = np.random.default_rng(seed)
    return cls(**sizes)


def _param(arr) -> Tensor:
    return Tensor(np.asarray(arr, dtype=np.float32), requires_grad=True)


def _uniform(bound, shape):
    return _INIT[0].uniform(-bound, bound, size=shape)


class Linear(Module):
    def __init__(self, i: int, o: int):
        bound = 1 / math.sqrt(i)
        self.W = _param(_uniform(bound, (i, o)))
        self.b = _param(_uniform(bound, (o,)))

    def __call__(self, x):
        return x @ self.W + self.b


class Conv2d(Module):
    def __init__(self, i: int, o: int, k: int, pad: int = 0, stride: int = 1):
        bound = 1 / math.sqrt(i * k * k)
        self.W = _param(_uniform(bound, (o, i, k, k)))
        self.b = _param(_uniform(bound, (o,)))
        self.k, self.pad, self.stride = k, pad, stride

    def __call__(self, x):
        return _conv2d(x, self.W, self.b, self.k, self.stride, self.pad)


class MaxPool2d(Module):
    def __init__(self, k: int):
        self.k = k

    def __call__(self, x):
        return _maxpool(x, self.k)


class Embedding(Module):
    def __init__(self, v: int, d: int):
        self.W = _param(_INIT[0].standard_normal((v, d)))

    def __call__(self, idx):
        W = self.W

        def back(g):
            gW = np.zeros_like(W.data)
            np.add.at(gW, idx.data, g)
            return (gW,)
        return _op(W.data[idx.data], (W,), back)


class Dropout(Module):
    def __init__(self, p: float):
        self.p = p
        self.rng = np.random.default_rng(0)

    def __call__(self, x):
        if not _GRAD[0] or self.p == 0.0:
            return x
        keep = (self.rng.random(x.data.shape) >= self.p).astype(x.data.dtype) / (1.0 - self.p)
        return _op(x.data * keep, (x,), lambda g: (g * keep,))


class LayerNorm(Module):
    def __init__(self, d: int):
        self.gamma = _param(np.ones(d))
        self.beta = _param(np.zeros(d))

    def __call__(self, x):
        gamma, beta, eps = self.gamma, self.beta, 1e-5
        mu = x.data.mean(-1, keepdims=True)
        rstd = 1 / np.sqrt(x.data.var(-1, keepdims=True) + eps)
        xhat = (x.data - mu) * rstd

        def back(g):
            dxhat = g * gamma.data
            dx = rstd * (dxhat - dxhat.mean(-1, keepdims=True) - xhat * (dxhat * xhat).mean(-1, keepdims=True))
            return dx, _unb(g * xhat, gamma.shape), _unb(g, beta.shape)
        return _op(xhat * gamma.data + beta.data, (x, gamma, beta), back)


def _conv2d(x, W, b, k, s, p):
    """im2col + one matrix product (BLAS) each way."""
    N, C, H, Wd = x.shape
    O = W.shape[0]
    xp = np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p))) if p else x.data
    Ho, Wo = (H + 2 * p - k) // s + 1, (Wd + 2 * p - k) // s + 1
    st = xp.strides
    win = np.lib.stride_tricks.as_strided(
        xp, shape=(N, Ho, Wo, C, k, k), strides=(st[0], st[2] * s, st[3] * s, st[1], st[2], st[3]))
    cols = np.ascontiguousarray(win).reshape(N * Ho * Wo, C * k * k)
    Wm = W.data.reshape(O, C * k * k)
    out = (cols @ Wm.T + b.data).reshape(N, Ho, Wo, O).transpose(0, 3, 1, 2)

    def back(g):
        g2 = g.transpose(0, 2, 3, 1).reshape(N * Ho * Wo, O)
        gW = (g2.T @ cols).reshape(W.shape)
        gb = g2.sum(axis=0)
        gcols = (Wm.T @ g2.T).reshape(C, k, k, N, Ho, Wo)   # contiguous per (i, j)
        gxp = np.zeros((C, N) + xp.shape[2:], dtype=g.dtype)
        for i in range(k):
            for j in range(k):
                gxp[:, :, i:i + s * Ho:s, j:j + s * Wo:s] += gcols[:, i, j]
        gxp = gxp.transpose(1, 0, 2, 3)
        return (gxp[:, :, p:p + H, p:p + Wd] if p else gxp), gW, gb
    return _op(np.ascontiguousarray(out, dtype=x.data.dtype), (x, W, b), back)


def _maxpool(x, k):
    """Elementwise max over the k*k strided views; the gradient goes to the
    first maximum in each window, like torch."""
    N, C, H, W = x.shape
    Ho, Wo = H // k, W // k
    views = [x.data[:, :, i:i + k * Ho:k, j:j + k * Wo:k] for i in range(k) for j in range(k)]
    out = views[0].copy()
    for v in views[1:]:
        np.maximum(out, v, out=out)

    def back(g):
        gx = np.zeros(x.shape, dtype=g.dtype)
        free = np.ones(out.shape, dtype=bool)
        for n, v in enumerate(views):
            hit = (v == out) & free
            gx[:, :, n // k:n // k + k * Ho:k, n % k:n % k + k * Wo:k] = g * hit
            free &= ~hit
        return (gx,)
    return _op(out, (x,), back)


# ---------------------------------------------------------------- builtins
def b_relu(x):
    return _op(np.maximum(x.data, 0), (x,), lambda g: (g * (x.data > 0),))


def b_sigmoid(x):
    s = 1 / (1 + np.exp(-x.data))
    return _op(s, (x,), lambda g: (g * s * (1 - s),))


def b_tanh(x):
    t = np.tanh(x.data)
    return _op(t, (x,), lambda g: (g * (1 - t * t),))


def b_exp(x):
    if isinstance(x, (int, float)):
        return math.exp(x)
    e = np.exp(x.data)
    return _op(e, (x,), lambda g: (g * e,))


def b_log(x):
    if isinstance(x, (int, float)):
        return math.log(x)
    return _op(np.log(x.data), (x,), lambda g: (g / x.data,))


def b_gelu(x):
    c, d = math.sqrt(2 / math.pi), x.data
    t = np.tanh(c * (d + 0.044715 * d ** 3))

    def back(g):
        return (g * (0.5 * (1 + t) + 0.5 * d * (1 - t * t) * c * (1 + 3 * 0.044715 * d * d)),)
    return _op(0.5 * d * (1 + t), (x,), back)


def _log_softmax(d, dim):
    m = d.max(axis=dim, keepdims=True)
    return d - m - np.log(np.exp(d - m).sum(axis=dim, keepdims=True))


def b_softmax(x, dim=-1):
    s = np.exp(_log_softmax(x.data, dim))
    return _op(s, (x,), lambda g: (s * (g - (g * s).sum(axis=dim, keepdims=True)),))


def b_log_softmax(x, dim=-1):
    ls = _log_softmax(x.data, dim)
    return _op(ls, (x,), lambda g: (g - np.exp(ls) * g.sum(axis=dim, keepdims=True),))


def _expand(g, x, dim):
    return np.broadcast_to(g if dim is None else np.expand_dims(g, dim), x.shape)


def b_sum(x, dim=None):
    out = np.asarray(x.data.sum(axis=dim))
    return _op(out, (x,), lambda g: (_expand(g, x, dim).copy(),))


def b_mean(x, dim=None):
    n = x.data.size if dim is None else x.shape[dim]
    out = np.asarray(x.data.mean(axis=dim), dtype=x.data.dtype)
    return _op(out, (x,), lambda g: (_expand(g, x, dim) / n,))


def b_std(x, dim=None, sample=False):
    n = x.data.size if dim is None else x.shape[dim]
    m = n - 1 if sample else n      # the divisor: n - 1 for the sample std (torch's default), n for the population std
    d = x.data - x.data.mean(axis=dim, keepdims=True)
    s = np.sqrt((d * d).sum(axis=dim, keepdims=True) / m)
    out = np.asarray(s.reshape(()) if dim is None else s.squeeze(dim), dtype=x.data.dtype)

    def back(g):     # d std / d x_i = (x_i - mean) / (m * std)
        return (np.asarray(g).reshape(s.shape) * d / (m * np.where(s == 0, 1, s)),)
    return _op(out, (x,), back)


def b_round(x):
    if isinstance(x, (int, float)):
        return float(np.round(x))
    return _op(np.round(x.data), (x,), lambda g: (np.zeros_like(g),))


def b_abs(x):
    if isinstance(x, (int, float)):
        return abs(x)
    return _op(np.abs(x.data), (x,), lambda g: (g * np.sign(x.data),))


def _extreme(x, dim, f):
    """max/min; the gradient is shared equally among ties (as torch.amax/amin)."""
    out = np.asarray(f(x.data, axis=dim))

    def back(g):
        mask = x.data == (out if dim is None else np.expand_dims(out, dim))
        cnt = mask.sum(axis=dim, keepdims=dim is not None)
        return (_expand(g, x, dim) * mask / cnt,)
    return _op(out, (x,), back)


def b_max(x, dim=None):
    return _extreme(x, dim, np.max)


def b_min(x, dim=None):
    return _extreme(x, dim, np.min)


def b_argmax(x, dim):
    return Tensor(x.data.argmax(axis=dim).astype(np.int64))


def b_reshape(x, shape):
    return _op(x.data.reshape(shape), (x,), lambda g: (g.reshape(x.shape),))


def b_flatten(x):
    return b_reshape(x, (x.shape[0], -1))


def b_unsqueeze(x, dim):
    shape = list(x.shape)
    shape.insert(dim, 1)
    return b_reshape(x, tuple(shape))


def b_transpose(x, a, b):
    return _op(np.swapaxes(x.data, a, b), (x,), lambda g: (np.swapaxes(g, a, b),))


def b_cast(x, dtype):
    floaty = x.data.dtype.kind == "f" and np.dtype(dtype).kind == "f"
    return _op(x.data.astype(dtype), (x,) if floaty else (), lambda g: (g.astype(x.data.dtype),))


def b_item(x):
    return x.data.item()


def b_randn(shape, seed):
    return Tensor(np.random.default_rng(seed).standard_normal(shape, dtype=np.float32))


def b_randint(shape, low, high, seed):
    return Tensor(np.random.default_rng(seed).integers(low, high, size=shape, dtype=np.int64))


def b_zeros(shape, dtype=f32):
    return Tensor(np.zeros(shape, dtype=dtype))


def b_ones(shape, dtype=f32):
    return Tensor(np.ones(shape, dtype=dtype))


def b_cross_entropy(logits, target):
    n = logits.shape[0]
    ls = _log_softmax(logits.data, -1)
    t = target.data
    bad = t[(t < 0) | (t >= ls.shape[-1])]
    if bad.size:
        raise IndexError(f"Target {int(bad[0])} is out of bounds.")
    loss = np.asarray(-ls[np.arange(n), t].mean(), dtype=logits.data.dtype)

    def back(g):
        d = np.exp(ls)
        d[np.arange(n), t] -= 1
        return (g * d / n,)
    return _op(loss, (logits,), back)


def b_mse(a, b):
    diff = a.data - b.data
    n = diff.size
    return _op(np.asarray((diff ** 2).mean(), dtype=a.data.dtype), (a, b),
               lambda g: (g * 2 * diff / n, -g * 2 * diff / n))


def b_accuracy(logits, target):
    return float((logits.data.argmax(-1) == target.data).mean())


def _params(model) -> list:
    return [p for m in (model if isinstance(model, tuple) else (model,)) for p in m.parameters()]


class SGD:
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.params, self.lr, self.momentum, self.decay = list(params), lr, momentum, weight_decay
        self.last = {}

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad + self.decay * p.data if self.decay else p.grad
            if self.momentum:
                g = self.last[i] = self.momentum * self.last[i] + g if i in self.last else g
            p.data -= (self.lr * g).astype(p.data.dtype)


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0, apart=False):
        self.decay, self.apart = weight_decay, apart
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = list(params), lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.decay and self.apart:
                p.data -= (self.lr * self.decay * p.data).astype(p.data.dtype)
            elif self.decay:
                g = g + self.decay * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g ** 2
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= (self.lr * mh / (np.sqrt(vh) + self.eps)).astype(p.data.dtype)


def b_sgd(model, lr, momentum=0.0, weight_decay=0.0):
    return SGD(_params(model), lr, momentum, weight_decay)


def b_adam(model, lr=0.001, weight_decay=0.0):
    return Adam(_params(model), lr, weight_decay=weight_decay)


def b_adamw(model, lr=0.001, weight_decay=0.01):
    return Adam(_params(model), lr, weight_decay=weight_decay, apart=True)


def b_step(opt, loss):
    for p in opt.params:
        p.grad = None
    backward(loss)
    opt.step()
    return float(loss.data)


_STATE_NAMES = {"W": "weight", "b": "bias", "gamma": "weight", "beta": "bias"}


def state(model, prefix: str = "") -> dict:
    """Weights as numpy arrays in PyTorch state_dict naming and layout (Linear weight is [out, in])."""
    out = {}
    for name, v in vars(model).items():
        if isinstance(v, Module):
            out.update(state(v, prefix + name + "."))
        elif isinstance(v, Tensor) and v.requires_grad:
            out[prefix + _STATE_NAMES[name]] = v.data.T if isinstance(model, Linear) and name == "W" else v.data
    return out


def set_state(model, st: dict, prefix: str = "") -> None:
    for name, v in vars(model).items():
        if isinstance(v, Module):
            set_state(v, st, prefix + name + ".")
        elif isinstance(v, Tensor) and v.requires_grad:
            a = st[prefix + _STATE_NAMES[name]]
            v.data = np.array(a.T if isinstance(model, Linear) and name == "W" else a, dtype=np.float32)


def is_tensor(x) -> bool:
    return isinstance(x, Tensor)


def tensor_parts(x):
    """(shape list, dtype name, numpy array) for printing."""
    return list(x.shape), str(x.data.dtype), x.data


# ---------------------------------------------------------------- rows and datasets
def from_numpy(a):
    return Tensor(a)


def b_sqrt(x):
    if isinstance(x, (int, float)):
        return math.sqrt(x)
    r = np.sqrt(x.data)
    return _op(r, (x,), lambda g: (g / (2 * r),))


def _rows(x, idx):
    def back(g):
        out = np.zeros_like(x.data, dtype=g.dtype)
        if isinstance(idx, slice):
            out[idx] += g
        else:
            np.add.at(out, idx, g)
        return (out,)
    return _op(x.data[idx], (x,), back)


def index(x, key):
    def back(g):
        out = np.zeros_like(x.data, dtype=g.dtype)
        out[key] += g
        return (out,)
    return _op(x.data[key], (x,), back)


def b_slice(x, start, end):
    n = x.shape[0]
    if not 0 <= start <= end <= n:
        raise IndexError(f"slice {start}..{end} is out of range for dim 0 of size {n}")
    return _rows(x, slice(start, end))


def b_take(x, idx):
    i, n = idx.data, x.shape[0]
    if i.size and (i.min() < 0 or i.max() >= n):
        raise IndexError(f"take: index out of range for dim 0 of size {n}")
    return _rows(x, i)


def b_rows(x):
    return x.shape[0]


def b_size(x, dim):
    return x.shape[dim]


def _cols(x, sel):
    def back(g):
        out = np.zeros_like(x.data, dtype=g.dtype)
        out[:, sel] += g
        return (out,)
    return _op(x.data[:, sel], (x,), back)


def b_col(x, k):
    if not 0 <= k < x.shape[1]:
        raise IndexError(f"col {k} is out of range for {x.shape[1]} columns")
    return _cols(x, k)


def b_cols(x, start, end):
    if not 0 <= start < end <= x.shape[1]:
        raise IndexError(f"cols {start}..{end} is out of range for {x.shape[1]} columns")
    return _cols(x, slice(start, end))


def b_select(x, mask):
    m = mask.data.astype(bool)
    if m.shape[0] != x.shape[0]:
        raise IndexError(f"select: the mask has {m.shape[0]} rows but x has {x.shape[0]}")
    return _rows(x, np.nonzero(m)[0])


def b_arange(n):
    return Tensor(np.arange(n, dtype=np.int64))


def b_randperm(n, seed):
    return Tensor(np.random.default_rng(seed).permutation(n).astype(np.int64))


def b_shuffle(data, seed):
    """Rows of every tensor in one random order (the same as randperm(n, seed=seed) + take)."""
    xs = data if isinstance(data, tuple) else (data,)
    n = xs[0].shape[0]
    if any(x.shape[0] != n for x in xs):
        raise ValueError(f"shuffle: row counts differ: {[x.shape[0] for x in xs]}")
    p = b_randperm(n, seed)
    out = tuple(_rows(x, p.data) for x in xs)
    return out if isinstance(data, tuple) else out[0]


def b_batches(xs, size, seed):
    """Minibatches of `size` rows of every tensor in xs, shuffled together when seed is given (same order as
    randperm(n, seed=seed) + take); the last partial batch is dropped."""
    n = xs[0].shape[0]
    if size <= 0:
        raise ValueError(f"batches: size must be positive, got {size}")
    if any(x.shape[0] != n for x in xs):
        raise ValueError(f"batches: row counts differ: {[x.shape[0] for x in xs]}")
    if seed is not None:
        p = b_randperm(n, seed).data
        xs = tuple(_rows(x, p) for x in xs)
    for i in range(n // size):
        yield tuple(index(x, (slice(i * size, (i + 1) * size),)) for x in xs)


def b_concat(xs, dim):
    ends = np.cumsum([x.shape[dim] for x in xs])

    def back(g):
        return tuple(np.split(g, ends[:-1], axis=dim))
    return _op(np.concatenate([x.data for x in xs], axis=dim), tuple(xs), back)


def torch_op(name, *args, **kw):
    raise RuntimeError(f"`{name}` needs PyTorch (pip install torch)")
