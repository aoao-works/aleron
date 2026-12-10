"""What a PyTorch program saved as .ale may use beside PyTorch, without importing it."""
from __future__ import annotations

import copy as _copy
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, mse_loss as mse  # noqa: F401

torch.manual_seed(0)


def stop(path, why):
    print(f"error: cannot read {path}: {why}", flush=True)
    sys.exit(1)


def read_csv(path, cols=None, header=None):
    """The rows of a file of numbers, as a float tensor; a first line that is not numbers is left out."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = [x for x in f.read().splitlines() if x.strip()]
        skip = int(bool(lines) and not any(number(v) for v in lines[0].split(",")) if header is None else header)
        rows = np.array([x.split(",") for x in lines[skip:]], dtype=np.float32)
    except OSError as ex:
        stop(path, ex.strerror or ex)
    except ValueError as ex:
        stop(path, ex)
    return torch.from_numpy(rows)


def number(text) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def read_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError) as ex:
        stop(path, getattr(ex, "strerror", None) or ex)


def rows_of(x):
    return x[0] if len(x) == 1 and isinstance(x[0], (tuple, list)) else x


def batches(*x, size=32, seed=None):
    """Minibatches of `size` rows, in a new order every time."""
    many = len(x) > 1 or isinstance(x[0], (tuple, list))
    x = rows_of(x)
    g = None if seed is None else torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x[0]), generator=g)
    for i in range(0, len(order) - size + 1, size):
        k = order[i:i + size]
        yield tuple(t[k] for t in x) if many else x[0][k]


def shuffle(*x, seed=None):
    many = len(x) > 1 or isinstance(x[0], (tuple, list))
    x = rows_of(x)
    order = torch.randperm(len(x[0]), generator=None if seed is None else torch.Generator().manual_seed(seed))
    return tuple(t[order] for t in x) if many else x[0][order]


def step(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def accuracy(scores, y):
    return (scores.argmax(dim=1) == y).float().mean().item()


def copy(m):
    return _copy.deepcopy(m)


def parameters(m):
    if isinstance(m, nn.Module):
        return m.parameters()
    return [p for x in m for p in (x.parameters() if isinstance(x, nn.Module) else [x])]


def adam(m, lr=0.001, **kw):
    return torch.optim.Adam(parameters(m), lr=lr, **kw)


def adamw(m, lr=0.001, **kw):
    return torch.optim.AdamW(parameters(m), lr=lr, **kw)


def sgd(m, lr, **kw):
    return torch.optim.SGD(parameters(m), lr=lr, **kw)


def save_model(m, path):
    torch.save(m.state_dict(), path)


def load_model(m, path):
    m.load_state_dict(torch.load(path, weights_only=True))
    return m
