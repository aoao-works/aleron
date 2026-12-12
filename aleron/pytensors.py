"""PyTorch for pytypes.py: what its functions, modules and tensors give, and what they refuse.

PyTorch itself is asked, on tensors that have a shape and a dtype but no data (the `meta` device). Where a shape is not
known, only a call that PyTorch refuses whatever the shape is (a str for a number, an argument too few) is reported."""
from __future__ import annotations

import ast
import sys
import warnings

from . import pytypes as T
from . import trees
from .pytypes import ANY, BOOL, FLOAT, INT, NONE, STR, Ext, P, Seq, Tup, Wrong, XI

BAD = {"save", "load", "seed", "manual_seed", "compile", "from_numpy", "from_file", "frombuffer", "initial_seed", "hub", "asarray",
       "as_tensor", "typename", "is_tensor", "no_grad", "enable_grad", "inference_mode", "device", "Generator", "equal", "allclose"}
# functions and methods that always give one tensor
GIVES = set("""randn rand zeros ones full tensor arange linspace randperm randint eye empty randn_like rand_like zeros_like ones_like
full_like stack cat concat concatenate where exp log sqrt abs tanh sigmoid relu gelu softmax log_softmax silu leaky_relu elu dropout
mean sum std var reshape view flatten permute transpose t squeeze unsqueeze float long int bool double half detach cpu clone
argmax argmin argsort matmul mm bmm pow clamp repeat expand contiguous round floor ceil sin cos masked_fill gather index_select
cross_entropy mse_loss l1_loss nll_loss binary_cross_entropy binary_cross_entropy_with_logits smooth_l1_loss huber_loss one_hot
normalize pad interpolate cosine_similarity max_pool2d avg_pool2d layer_norm einsum outer dot cumsum tril triu eq ne lt gt le ge
from_numpy as_tensor index_add scatter scatter_add flip roll square reciprocal logical_not logical_and logical_or isnan softplus""".split())
SKIP = {"item", "tolist", "numpy", "backward", "register_hook", "retain_grad", "requires_grad_", "share_memory_", "pin_memory",
        "__array__", "apply_", "map_", "cuda", "to", "type", "new_tensor", "nonzero", "unique", "bincount"}
FULL = 10_000_000_000
GROW = ("parametriz", "prune", "weight_norm", "spectral_norm", "add_module", "register_", "setattr", "fuse", "quantiz")
# what gives as many tensors as a size says
SPLITS = {"chunk", "split", "unbind", "tensor_split", "split_with_sizes", "hsplit", "vsplit", "dsplit", "unsafe_chunk", "unsafe_split"}


class Unknown(Exception):
    pass


class TO(XI):
    """An object of PyTorch: a tensor, a module, an optimizer, a dtype. `val`: one like it, on the meta device.
    `scores`: the tensor is what a whole model gave (one row per example), or its softmax."""
    scores = False

    def __init__(self, cls, val=None):
        self.cls, self.val = cls, val

    def sig(self):
        if self.val is None:
            return (self.cls, None)
        if hasattr(self.val, "shape") and hasattr(self.val, "dtype"):
            return (self.cls, tuple(self.val.shape), str(self.val.dtype))
        return (self.cls, repr(self.val))


class Torch:
    def __init__(self, walker):
        import torch
        self.w, self.torch, self.nn = walker, torch, torch.nn
        self.tensor = TO(torch.Tensor)
        # a module may get attributes that its class does not make: parametrize.register_parametrization(layer, ...),
        # prune.l1_unstructured(layer, ...) (weight_orig), m.register_buffer(...), m.add_module(...)
        self.grows = any(isinstance(n, ast.Call) and any(k in trees.text(n.func) for k in GROW)
                         for n in trees.walk(walker.tree))

    def is_tensor(self, t) -> bool:
        return isinstance(t, TO) and t.cls is self.torch.Tensor

    def is_module(self, t) -> bool:
        return isinstance(t, TO) and isinstance(t.cls, type) and issubclass(t.cls, self.nn.Module)

    def makes_module(self, cls) -> bool:
        """A class of the program that is an nn.Module."""
        return net(cls, self.nn)

    def is_optimizer(self, t) -> bool:
        return isinstance(t, TO) and isinstance(t.cls, type) and issubclass(t.cls, self.torch.optim.Optimizer)

    # ---- values
    def real(self, t, dummy=False):
        """The value that a kind stands for; with `dummy`, one of that kind."""
        if isinstance(t, P):
            if t.name == "None":
                return None
            if t.val is ...:
                if not dummy:
                    raise Unknown
                return {**T.SAMPLES, "int": 2}[t.name]
            if isinstance(t.val, int) and abs(t.val) > FULL:
                raise Unknown
            return t.val
        if isinstance(t, Tup):
            return tuple(self.real(x, dummy) for x in t.items)
        if isinstance(t, Ext):
            return t.obj
        if isinstance(t, TO):
            if t.val is not None:
                return t.val
            if dummy and self.is_tensor(t):
                return self.torch.zeros(2, 2, 2, 2, device="meta")
        if isinstance(t, Seq) and dummy and t.kind == "list":
            return [] if t.elem is None else [self.real(t.elem, dummy)]
        raise Unknown

    def give(self, v, exact):
        torch = self.torch
        if isinstance(v, torch.Tensor):
            return TO(torch.Tensor, v if exact and v.is_meta else None)
        if isinstance(v, self.nn.Module):
            return TO(type(v), v if exact else None)
        if isinstance(v, torch.Size):
            return Tup(P("int", x) for x in v) if exact else ANY
        if type(v) is tuple:
            return Tup(self.give(x, exact) for x in v)
        if v is None:
            return NONE
        if type(v) in (bool, int, float, str):
            return P(type(v).__name__, v if exact else ...)
        if isinstance(v, torch.dtype):
            return TO(torch.dtype, v if exact else None)
        return ANY

    def run(self, f, args, kw, name, start=()):
        """Call `f` as the program does; `start`: what comes before its arguments."""
        exact = True
        try:
            vals, kws = [self.real(a) for a in args], {k: self.real(v) for k, v in kw.items()}
        except Unknown:
            exact = False
            try:
                vals, kws = [self.real(a, True) for a in args], {k: self.real(v, True) for k, v in kw.items()}
            except Unknown:
                return None
        return self.attempt(lambda: f(*start, *vals, **kws), name, exact)

    def attempt(self, do, name, exact):
        torch = self.torch
        try:
            with warnings.catch_warnings(), torch.device("meta"), torch.no_grad():
                warnings.simplefilter("ignore")
                got = do()
                if not exact and type(got) in (tuple, list) and name.lstrip(".") in SPLITS:
                    return T.Seq("tuple", TO(torch.Tensor))     # (as many as a shape that is not known gives)
                return self.give(got, exact)
        except NotImplementedError as ex:
            if "missing the required \"forward\"" in str(ex):
                raise Wrong("E0202", f"`{name}`: {first(ex)}") from None
        except TypeError as ex:
            if not ("ot supported between" in str(ex) and not exact):
                raise Wrong("E0202" if "argument" in str(ex) else "E0201", f"`{name}`: {first(ex)}") from None
        except (RuntimeError, ValueError, IndexError, AssertionError) as ex:
            text = first(ex)
            if exact and text and not any(x in text.lower() for x in ("meta", "device", "generator", "internal", "not implemented", "cuda", "complex",
                                                                      "storage", "data-dependent")):
                raise Wrong("E0303" if "dtype" in text or "scalar type" in text else "E0301", f"`{name}`: {text}") from None
        except Exception:
            pass
        return None

    # ---- names
    def attr(self, t, name, node):
        torch = self.torch
        if name in self.w.stored and not (t.val is None and self.is_tensor(t)):
            return ANY
        if self.is_tensor(t):
            if not hasattr(torch.Tensor, name):
                raise Wrong("E0101", f"a Tensor has no `{name}`", T.near(name, dir(torch.Tensor)))
            if name in ("shape", "dtype", "ndim") and t.val is not None:
                return self.give(getattr(t.val, name), True)
            if name in ("T", "mT"):
                return self.attempt(lambda: getattr(t.val, name), name, True) or TO(torch.Tensor) if t.val is not None else TO(torch.Tensor)
            return T.Bound(t, name) if callable(getattr(torch.Tensor, name)) else ANY
        if t.val is None or not isinstance(t.val, self.nn.Module):
            if hasattr(t.cls, name):
                return T.Bound(t, name) if callable(getattr(t.cls, name)) else ANY
            if self.is_optimizer(t) and name not in ("param_groups", "state", "defaults"):
                raise Wrong("E0101", f"`{t.cls.__name__}` has no `{name}`", T.near(name, dir(t.cls)))
            return ANY
        if not hasattr(t.val, name):
            if self.grows:
                return ANY
            raise Wrong("E0101", f"`{t.cls.__name__}` has no `{name}`", T.near(name, dir(t.val)))
        v = getattr(t.val, name)
        if isinstance(v, (torch.Tensor, self.nn.Module, int, float, str)):
            return self.give(v, True)
        return T.Bound(t, name) if callable(v) else ANY

    def index(self, t, e):
        """`t[...]`"""
        if not self.is_tensor(t):
            return ANY

        def part(x):
            if isinstance(x, ast.Slice):
                try:
                    return slice(*(None if y is None else self.real(self.w.ev(y)) for y in (x.lower, x.upper, x.step)))
                except Unknown:
                    k = self.batch(x)
                    if k is None:
                        raise
                    return slice(0, k)
            return self.real(self.w.ev(x))
        whole = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]
        for x in whole:
            if not isinstance(x, ast.Slice) and all(isinstance(m, P) and m.name in ("str", "float") for m in T.members(self.w.ev(x))):
                raise Wrong("E0201", f"a Tensor is indexed by ints, slices and tensors, not {T.article(self.w.ev(x))}")
        if t.val is None:
            return TO(self.torch.Tensor)
        try:
            k = tuple(part(x) for x in whole)
        except Unknown:
            return TO(self.torch.Tensor)
        return self.attempt(lambda: t.val[k], ast.unparse(e)[:40], True) or TO(self.torch.Tensor)

    def batch(self, s) -> int | None:
        """The length of `x[i:i + 32]` or `x[i * 32:(i + 1) * 32]` where `i` is known only when it runs: a whole batch. What
        fails for a whole batch fails when the program runs, which takes whole batches (all but perhaps the last)."""
        if s.step is not None or s.lower is None or s.upper is None:
            return None
        lo, hi = s.lower, s.upper
        same = lambda a, b: ast.dump(a) == ast.dump(b)
        k = None
        if isinstance(hi, ast.BinOp) and isinstance(hi.op, ast.Add) and same(hi.left, lo):
            k = hi.right                                              # x[i:i + k]
        elif isinstance(lo, ast.BinOp) and isinstance(lo.op, ast.Mult) and isinstance(hi, ast.BinOp) and isinstance(hi.op, ast.Mult) \
                and same(lo.right, hi.right) and isinstance(hi.left, ast.BinOp) and isinstance(hi.left.op, ast.Add) \
                and same(hi.left.left, lo.left) and isinstance(hi.left.right, ast.Constant) and hi.left.right.value == 1:
            k = lo.right                                              # x[i * k:(i + 1) * k]
        if k is None:
            return None
        try:
            v = self.real(self.w.ev(k))
        except Unknown:
            return None
        return v if type(v) is int and v > 0 else None

    def op(self, sign, fn, a, b):
        tensors = [self.is_tensor(x) for x in (a, b)]
        if not any(tensors):
            for x in (a, b):
                if self.is_module(x) or self.is_optimizer(x):
                    raise Wrong("E0201", f"`{sign}` is not defined for {T.show(a)} and {T.show(b)}")
            return ANY
        got = self.run(fn, [a, b], {}, sign)
        return got if isinstance(got, TO) else TO(self.torch.Tensor) if got is None and all(
            t or isinstance(x, P) for t, x in zip(tensors, (a, b))) else ANY

    # ---- calls
    def bind(self, f, args, kw, name, me=False):
        try:
            import inspect
            inspect.signature(f).bind(*([None] if me else []), *args, **kw)
        except TypeError as ex:
            raise Wrong("E0202", f"`{name}`: {ex}") from None
        except ValueError:
            pass

    def call_object(self, t, args, kw):
        """A module called: `model(x)`."""
        name = t.cls.__name__
        if not self.is_module(t):
            if self.is_tensor(t) or self.is_optimizer(t):
                raise Wrong("E0201", f"{T.article(t)} cannot be called")
            return ANY
        self.bind(t.cls.forward, args, kw, name, True)
        for x in (*args, *kw.values()):
            if self.is_module(x) or self.is_optimizer(x) or isinstance(x, T.Cls):
                raise Wrong("E0201", f"`{name}` takes tensors, not {T.article(x)}")
        if t.val is not None and args and self.is_tensor(args[0]) and args[0].val is not None:
            self.fits(t.val, tuple(args[0].val.shape))
        got = self.run(t.val, args, kw, name) if t.val is not None else None
        if got is not None:
            return got
        return ANY if any(n in name for n in ("RNN", "LSTM", "GRU", "Attention", "Transformer", "Identity", "Adaptive")) else TO(self.torch.Tensor)

    def model_out(self, got, e):
        """What a model called as a whole gives (`model(x)`, not `self.fc(x)` in its forward)."""
        if isinstance(got, TO) and self.is_tensor(got) and got.val is not None and got.val.dim() == 2 and isinstance(e, ast.Call) and not (
                isinstance(e.func, ast.Attribute) and isinstance(e.func.value, ast.Name) and e.func.value.id == "self"):
            out = TO(got.cls, got.val)
            out.scores = True
            return out
        return got

    def across(self, name, t, dim):
        """softmax / argmax over dim 0 of the scores of a model: across the examples, not the classes."""
        if isinstance(t, TO) and t.scores and dim is None and name.lstrip(".") in ("argmax", "argmin"):
            n, c = t.val.shape
            raise Wrong("W0619", f"`{name}` without a dim, of the model's scores [{n}, {c}]: one index into all {n * c} numbers, "
                                 f"not a class for each example", f"scores{name}(1)" if name[0] == "." else f"{name}(scores, dim=1)")
        if isinstance(t, TO) and t.scores and isinstance(dim, P) and dim.val in (0, -2):
            n, c = t.val.shape
            raise Wrong("W0619", f"`{name}` over dim 0 of the model's scores [{n}, {c}]: across the {n} examples, not the {c} classes",
                        f"scores{name}(1)" if name[0] == "." else f"{name}(scores, dim=1)")

    def fits(self, m, shape) -> None:
        """The layers that are used most, given a tensor of the wrong size: what they take, and the layer that would take it."""
        nn = self.nn
        if not shape:
            return
        if type(m) is nn.Sequential:
            x = self.torch.zeros(shape, device="meta")
            for k, part in enumerate(m):
                try:
                    self.fits(part, tuple(x.shape))
                except Wrong as w:
                    raise Wrong(w.code, f"item {k} of `Sequential`: {w.msg}", w.fix) from None
                try:
                    with warnings.catch_warnings(), self.torch.no_grad():
                        warnings.simplefilter("ignore")
                        x = part(x)
                except Exception:
                    return
                if not isinstance(x, self.torch.Tensor):
                    return
            return
        if type(m) is nn.Linear and shape[-1] != m.in_features:
            raise Wrong("E0301", f"`Linear({m.in_features} -> {m.out_features})` takes [..., {m.in_features}], got {list(shape)}",
                        f"nn.Linear({shape[-1]}, {m.out_features}), or a tensor of {m.in_features} features")
        kinds = {nn.Conv1d: 2, nn.Conv2d: 3, nn.Conv3d: 4, nn.BatchNorm1d: None, nn.BatchNorm2d: 3, nn.BatchNorm3d: 4}
        if type(m) in kinds:
            k = kinds[type(m)] or (2 if len(shape) == 3 else 1)
            want = m.in_channels if hasattr(m, "in_channels") else m.num_features
            if len(shape) >= k and shape[-k] != want:
                kind = type(m).__name__
                fix = f"nn.{kind}({shape[-k]}, {m.out_channels}, ...)" if hasattr(m, "out_channels") else f"nn.{kind}({shape[-k]})"
                raise Wrong("E0301", f"`{kind}` takes {want} channels (dim {len(shape) - k} of {list(shape)}), got {shape[-k]}", fix)
        if type(m) in (nn.LSTM, nn.GRU, nn.RNN) and shape[-1] != m.input_size:
            kind = type(m).__name__
            raise Wrong("E0301", f"`{kind}` takes [..., {m.input_size}] (input_size), got {list(shape)}",
                        f"nn.{kind}({shape[-1]}, {m.hidden_size}, ...)")

    def chain(self, seq) -> None:
        """Layers of a Sequential that cannot follow each other, whatever comes in: Linear(784, 512) then Linear(256, 10)."""
        nn = self.nn
        keeps = (nn.ReLU, nn.GELU, nn.Tanh, nn.Sigmoid, nn.SiLU, nn.LeakyReLU, nn.ELU, nn.Mish, nn.Softplus, nn.Hardswish,
                 nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.Identity, nn.PReLU, nn.ReLU6,
                 nn.Softmax, nn.LogSoftmax, nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
                 nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d, nn.AdaptiveMaxPool2d, nn.ZeroPad2d,
                 nn.ReflectionPad2d, nn.ReplicationPad2d, nn.Upsample)
        feats = chans = None                 # the last dim after Linear layers; the channels after convolutions
        for k, m in enumerate(seq):
            kind = type(m)
            if kind is nn.Linear:
                if feats is not None and m.in_features != feats:
                    raise Wrong("E0301", f"item {k} of `Sequential`: `Linear({m.in_features} -> {m.out_features})` follows a layer "
                                         f"that gives {feats} features", f"nn.Linear({feats}, {m.out_features})")
                feats, chans = m.out_features, None
            elif kind in (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d):
                if chans is not None and m.in_channels != chans:
                    raise Wrong("E0301", f"item {k} of `Sequential`: `{kind.__name__}` takes {m.in_channels} channels, but the layer "
                                         f"before gives {chans}", f"nn.{kind.__name__}({chans}, {m.out_channels}, ...)")
                chans, feats = m.out_channels, None
            elif kind in (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.InstanceNorm2d, nn.GroupNorm):
                have = m.num_channels if kind is nn.GroupNorm else m.num_features
                was = chans if chans is not None else feats if kind is nn.BatchNorm1d else None
                if was is not None and have != was:
                    raise Wrong("E0301", f"item {k} of `Sequential`: `{kind.__name__}({have})` follows a layer that gives {was}",
                                f"nn.{kind.__name__}({was})")
            elif kind is nn.LayerNorm and feats is not None and tuple(m.normalized_shape) != (feats,):
                raise Wrong("E0301", f"item {k} of `Sequential`: `LayerNorm({list(m.normalized_shape)})` follows a layer that gives "
                                     f"{feats} features", f"nn.LayerNorm({feats})")
            elif not isinstance(m, keeps):
                feats = chans = None

    def method(self, t, name, args, kw, e):
        torch = self.torch
        if self.is_module(t):
            f = getattr(t.cls, name, None)
            if f is not None:
                self.bind(f, args, kw, f".{name}", True)
            return t if name in ("train", "eval", "to", "cpu", "cuda", "requires_grad_", "float", "double") else ANY
        if not self.is_tensor(t):
            f = getattr(t.cls, name, None)
            if f is not None and self.is_optimizer(t) and name in ("zero_grad", "state_dict"):
                self.bind(f, args, kw, f".{name}", True)
            return ANY
        if name == "item":
            if args or kw:
                raise Wrong("E0202", f"`.item()` takes no arguments, got {len(args) + len(kw)}")
            if t.val is None:
                return ANY
            return FLOAT if t.val.dtype.is_floating_point else BOOL if t.val.dtype == torch.bool else INT
        if name == "backward":
            return NONE
        if name in SKIP:
            return TO(torch.Tensor) if name in ("cuda", "to", "requires_grad_") else ANY
        if name in ("softmax", "log_softmax", "argmax", "argmin"):
            self.across(f".{name}", t, kw.get("dim", args[0] if args else None) if args or "dim" in kw or name in ("argmax", "argmin") else P("int", 1))
        got = self.run(getattr(torch.Tensor, name), [t, *args], kw, f".{name}")
        if name in ("softmax", "log_softmax", "sigmoid") and t.scores and isinstance(got, TO):
            got.scores = True
        return got if got is not None else TO(torch.Tensor) if name in GIVES else ANY

    def function(self, obj, args, kw, e):
        """A function or class of PyTorch; None: not one this module knows."""
        torch, nn = self.torch, self.nn
        mod, name = getattr(obj, "__module__", None) or "", getattr(obj, "__name__", "")
        if mod == "aleron.torchlib":
            return self.own(name, args, kw, e)
        if isinstance(obj, type):
            if issubclass(obj, nn.Module) and mod.startswith("torch.nn.modules"):
                if obj in (nn.Module, nn.ModuleList, nn.ModuleDict, nn.ParameterList):
                    return ANY
                self.bind(obj, args, kw, name)
                if obj is nn.Sequential:
                    for x in args:
                        if isinstance(x, (P, Ext, T.Func)) or self.is_tensor(x):
                            raise Wrong("E0201", f"`Sequential` takes modules, not {T.article(x)}")
                got = self.run(obj, args, kw, name)
                if obj is nn.Sequential and isinstance(got, TO) and got.val is not None:
                    self.chain(got.val)
                return got if got is not None else TO(obj)
            if issubclass(obj, torch.optim.Optimizer):
                return self.optimizer(obj, args, kw, name)
            return None
        known = mod == "torch.nn.functional" or getattr(torch, name, None) is obj and "torch" in (mod or "torch") or \
            getattr(nn.functional, name, None) is obj
        if not known or name in BAD or name.startswith("_") or name.startswith(("set_", "get_", "is_", "use_")):
            if known and name in GIVES:
                return TO(torch.Tensor)
            return None
        if name in ("softmax", "log_softmax", "argmax", "argmin") and args:
            self.across(name, args[0], kw.get("dim", args[1] if len(args) > 1 else None) if args[1:] or "dim" in kw or name in ("argmax", "argmin") else P("int", 1))
        got = self.run(obj, args, kw, name)
        if name in ("softmax", "log_softmax", "sigmoid") and args and isinstance(args[0], TO) and args[0].scores and isinstance(got, TO):
            got.scores = True
        return got if got is not None else TO(torch.Tensor) if name in GIVES else ANY

    def optimizer(self, obj, args, kw, name):
        params = args[0] if args else kw.get("params")
        if self.is_module(params) or isinstance(params, T.Inst) and net(params.cls, self.nn):
            raise Wrong("E0201", f"`{name}` takes the parameters of a model: model.parameters()", "model.parameters()")
        p = [self.nn.Parameter(self.torch.zeros(2))]
        rest = {k: v for k, v in kw.items() if k != "params"}
        try:
            vals, kws = [self.real(a) for a in args[1:]], {k: self.real(v) for k, v in rest.items()}
        except Unknown:
            return TO(obj)
        if all(type(v) in (int, float, bool) for v in (*vals, *kws.values())):
            return TO(obj)                   # (making one loads much of PyTorch)
        try:
            obj(p, *vals, **kws)
        except (TypeError, ValueError) as ex:
            raise Wrong("E0202", f"`{name}`: {first(ex)}") from None
        except Exception:
            pass
        return TO(obj)

    KINDS = {"step": ("an optimizer", "a tensor"), "accuracy": ("a tensor", "a tensor"), "save_model": ("a model", "a str"),
             "load_model": ("a model", "a str"), "read_csv": ("a str",), "read_file": ("a str",)}

    def own(self, name, args, kw, e):
        """The short forms of `aleron guide ml`."""
        from . import torchlib
        self.bind(getattr(torchlib, name), args, kw, name)
        for want, t in zip(self.KINDS.get(name, ()), args):
            fits = [want == "an optimizer" and self.is_optimizer(m) or want == "a tensor" and self.is_tensor(m) or
                    want == "a model" and (self.is_module(m) or isinstance(m, T.Inst) and not (isinstance(m, T.Cls))) or
                    want == "a str" and isinstance(m, P) and m.name == "str" or
                    not isinstance(m, (P, Tup, TO, T.Inst)) or want == "a str" and not isinstance(m, (P, TO, Tup))
                    for m in T.members(t)]
            if not any(fits):
                sig = {"step": "step(opt, loss)", "accuracy": "accuracy(scores, y)"}.get(name, f"{name}({'model, path' if 'model' in name else 'path'})")
                raise Wrong("E0201", f"`{name}` gets {T.article(t)} where {want} belongs", sig)
        if name in ("adam", "adamw", "sgd"):
            rest = args[1:]
            got = self.optimizer(getattr(self.torch.optim, {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD"}[name]),
                                 [ANY, *rest], {k: v for k, v in kw.items() if k != "m"}, name)
            return got
        if name == "read_csv":
            return TO(self.torch.Tensor)
        if name == "batches":
            size = kw.get("size")
            if size is not None:
                self.w.numbers("batches", [size], ("int",), "a whole number as its size")
            many = args[0].items if len(args) == 1 and isinstance(args[0], Tup) else args
            items = [TO(self.torch.Tensor) if self.is_tensor(a) else ANY for a in many]
            for a in many:
                if isinstance(a, P):
                    raise Wrong("E0201", f"`batches` takes tensors, not {T.article(a)}", "batches(x, y, size=32)")
            return self.w.make(e, Seq, "iter", Tup(items) if len(many) > 1 or isinstance(args[0], Tup) else items[0])
        if name in ("step", "accuracy"):
            return FLOAT
        if name in ("copy", "load_model"):
            return args[0] if args and name == "copy" else ANY
        if name == "save_model":
            return NONE
        if name == "read_file":
            return STR
        return ANY


def net(cls, nn) -> bool:
    return any(isinstance(b, Ext) and b.obj is nn.Module for c in cls.mro() for b in c.bases)


def first(ex) -> str:
    return next((x.strip() for x in str(ex).splitlines() if x.strip()), "")[:200]


def uses(tree) -> bool:
    return any(isinstance(n, ast.Import) and any(a.name.split(".")[0] == "torch" for a in n.names) or
               isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "torch" and not n.level for n in trees.walk(tree))


def ready() -> bool:
    """Can PyTorch be loaded?"""
    if "torch" in sys.modules:
        return True
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False
