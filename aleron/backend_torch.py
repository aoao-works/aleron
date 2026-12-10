"""PyTorch backend. Same API as backend_numpy."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NAME = "torch"
f32, f64, i64, i32, bool_ = torch.float32, torch.float64, torch.int64, torch.int32, torch.bool
Tensor = torch.Tensor
grad_off = torch.no_grad


class Model(nn.Module):
    pass


def new_model(cls, seed: int, **sizes):
    torch.manual_seed(seed)
    return cls(**sizes)


def Linear(i, o):
    return nn.Linear(i, o)


def Conv2d(i, o, k, pad=0, stride=1):
    return nn.Conv2d(i, o, kernel_size=k, stride=stride, padding=pad)


def MaxPool2d(k):
    return nn.MaxPool2d(k)


def Embedding(v, d):
    return nn.Embedding(v, d)


def LayerNorm(d):
    return nn.LayerNorm(d)


class Dropout(nn.Module):
    """Active only while autograd records (training); generated code evaluates without autograd."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, self.p, training=torch.is_grad_enabled())


def _gen(seed):
    return torch.Generator().manual_seed(seed)


b_relu, b_sigmoid, b_tanh = torch.relu, torch.sigmoid, torch.tanh
b_gelu = F.gelu


def b_softmax(x, dim=-1):
    return torch.softmax(x, dim=dim)


def b_log_softmax(x, dim=-1):
    return torch.log_softmax(x, dim=dim)


def b_sum(x, dim=None):
    return x.sum() if dim is None else x.sum(dim=dim)


def b_mean(x, dim=None):
    return x.mean() if dim is None else x.mean(dim=dim)


def b_std(x, dim=None, sample=False):
    c = 1 if sample else 0
    return x.std(correction=c) if dim is None else x.std(dim=dim, correction=c)


def b_abs(x):
    return abs(x) if isinstance(x, (int, float)) else torch.abs(x)


def b_round(x):
    return float(round(x)) if isinstance(x, (int, float)) else torch.round(x)


def b_max(x, dim=None):
    return x.amax() if dim is None else x.amax(dim=dim)


def b_min(x, dim=None):
    return x.amin() if dim is None else x.amin(dim=dim)


def b_argmax(x, dim):
    return x.argmax(dim=dim)


def b_flatten(x):
    return x.flatten(1)


def b_reshape(x, shape):
    return x.reshape(shape)


def b_unsqueeze(x, dim):
    return x.unsqueeze(dim)


def b_transpose(x, a, b):
    return x.transpose(a, b)


def b_cast(x, dtype):
    return x.to(dtype)


def b_item(x):
    return x.item()


def b_randn(shape, seed):
    return torch.randn(shape, generator=_gen(seed))


def b_randint(shape, low, high, seed):
    return torch.randint(low, high, tuple(shape), generator=_gen(seed))


def b_zeros(shape, dtype=f32):
    return torch.zeros(shape, dtype=dtype)


def b_ones(shape, dtype=f32):
    return torch.ones(shape, dtype=dtype)


def b_cross_entropy(logits, target):
    return F.cross_entropy(logits, target)


def b_mse(a, b):
    return F.mse_loss(a, b)


def b_accuracy(logits, target):
    with torch.no_grad():
        return (logits.argmax(-1) == target).float().mean().item()


class _Optim:
    """SGD / Adam with torch.optim's update rules (defaults: no momentum; betas 0.9, 0.999, eps 1e-8).
    Written here because the first use of torch.optim imports ~800 modules (torch._dynamo, sympy, ...):
    about 1 s on every run of a small program."""

    def __init__(self, model, lr: float, adam: bool, momentum=0.0, weight_decay=0.0, apart=False):
        self.momentum, self.decay, self.apart, self.last = momentum, weight_decay, apart, {}
        ms = model if isinstance(model, tuple) else (model,)
        self.params = [p for m in ms for p in m.parameters() if p.requires_grad]
        self.lr, self.adam, self.t = lr, adam, 0
        if adam:
            self.m = [torch.zeros_like(p) for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self) -> None:
        self.t += 1
        if not self.adam:
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                g = p.grad.add(p, alpha=self.decay) if self.decay else p.grad
                if self.momentum:
                    g = self.last[i] = self.last[i].mul_(self.momentum).add_(g) if i in self.last else g.clone()
                p.add_(g, alpha=-self.lr)
            return
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            if g is None:
                continue
            if self.decay and self.apart:
                p.mul_(1 - self.lr * self.decay)
            elif self.decay:
                g = g.add(p, alpha=self.decay)
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = (v.sqrt() / bc2 ** 0.5).add_(eps)
            p.addcdiv_(m, denom, value=-self.lr / bc1)


def b_sgd(model, lr, momentum=0.0, weight_decay=0.0):
    return _Optim(model, lr, False, momentum, weight_decay)


def b_adam(model, lr=0.001, weight_decay=0.0):
    return _Optim(model, lr, True, weight_decay=weight_decay)


def b_adamw(model, lr=0.001, weight_decay=0.01):
    return _Optim(model, lr, True, weight_decay=weight_decay, apart=True)


def b_step(opt, loss):
    # Backpropagate only into this optimizer's model: tensors computed from other (frozen) models are
    # constants here, so features computed once may be reused across steps.
    for p in opt.params:
        p.grad = None
    loss.backward(inputs=opt.params)
    opt.step()
    return loss.item()


def state(model) -> dict:
    """Weights as numpy arrays (the model's state_dict)."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def set_state(model, st: dict) -> None:
    model.load_state_dict({k: torch.from_numpy(st[k].astype("float32")) for k in model.state_dict()})


def is_tensor(x) -> bool:
    return isinstance(x, torch.Tensor)


def tensor_parts(x):
    return list(x.shape), str(x.dtype).replace("torch.", ""), x.detach().cpu().numpy()


# ---------------------------------------------------------------- rows and datasets
def from_numpy(a):
    return torch.from_numpy(a)


def b_sqrt(x):
    return math.sqrt(x) if isinstance(x, (int, float)) else torch.sqrt(x)


def b_exp(x):
    return math.exp(x) if isinstance(x, (int, float)) else torch.exp(x)


def b_log(x):
    return math.log(x) if isinstance(x, (int, float)) else torch.log(x)


def b_slice(x, start, end):
    n = x.shape[0]
    if not 0 <= start <= end <= n:
        raise IndexError(f"slice {start}..{end} is out of range for dim 0 of size {n}")
    return x[start:end]


def index(x, key):
    return x[key]


def b_take(x, idx):
    n = x.shape[0]
    if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError(f"take: index out of range for dim 0 of size {n}")
    return x.index_select(0, idx)


def b_rows(x):
    return x.shape[0]


def b_size(x, dim):
    return x.shape[dim]


def b_col(x, k):
    if not 0 <= k < x.shape[1]:
        raise IndexError(f"col {k} is out of range for {x.shape[1]} columns")
    return x[:, k]


def b_cols(x, start, end):
    if not 0 <= start < end <= x.shape[1]:
        raise IndexError(f"cols {start}..{end} is out of range for {x.shape[1]} columns")
    return x[:, start:end]


def b_select(x, mask):
    if mask.shape[0] != x.shape[0]:
        raise IndexError(f"select: the mask has {mask.shape[0]} rows but x has {x.shape[0]}")
    return x[mask.bool()]


def b_arange(n):
    return torch.arange(n, dtype=torch.int64)


def b_randperm(n, seed):
    return torch.randperm(n, generator=_gen(seed))


def b_shuffle(data, seed):
    """Rows of every tensor in one random order (the same as randperm(n, seed=seed) + take)."""
    xs = data if isinstance(data, tuple) else (data,)
    n = xs[0].shape[0]
    if any(x.shape[0] != n for x in xs):
        raise ValueError(f"shuffle: row counts differ: {[x.shape[0] for x in xs]}")
    p = b_randperm(n, seed)
    out = tuple(x.index_select(0, p) for x in xs)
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
        p = b_randperm(n, seed)
        xs = tuple(x.index_select(0, p) for x in xs)
    for i in range(n // size):
        yield tuple(x[i * size:(i + 1) * size] for x in xs)


def b_concat(xs, dim):
    return torch.cat(xs, dim=dim)


# ---------------------------------------------------------------- PyTorch's other operations (torchops.py)
def torch_op(name, *args, **kw):
    if "seed" in kw:
        kw["generator"] = _gen(kw.pop("seed"))
    if name == "dropout":
        return F.dropout(*args, **{"training": torch.is_grad_enabled(), **kw})
    if name == "std" and not {"correction", "unbiased"} & set(kw):
        kw["correction"] = 0                # as b_std
    if name in ("sort", "topk", "max", "min", "median", "mode"):
        out = getattr(args[0], name)(*args[1:], **kw)
        return out if isinstance(out, torch.Tensor) else tuple(out)
    if args and isinstance(args[0], Tensor) and hasattr(Tensor, name) and name != "where":
        return getattr(args[0], name)(*args[1:], **kw)
    return (getattr(F, name, None) or getattr(torch, name))(*args, **kw)
