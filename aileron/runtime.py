"""Runtime used by generated code: backend selection, Result, capabilities, I/O.

Backend: AILERON_BACKEND=torch|numpy|auto (default auto: torch if it loads, else numpy).
"""
from __future__ import annotations

import os
import sys
import urllib.parse
import urllib.request


def _load_backend():
    choice = os.environ.get("AILERON_BACKEND", "auto")
    if choice in ("auto", "torch"):
        try:
            from . import backend_torch
            return backend_torch
        except Exception:
            if choice == "torch":
                raise
    from . import backend_numpy
    return backend_numpy


_b = _load_backend()
globals().update({k: v for k, v in vars(_b).items() if not k.startswith("_")})
BACKEND = _b.NAME


def index_key(shape, parts):
    """Python index for x[.., i, a..b]: None = all, (a, b) = slice, int = one index; checked against shape."""
    key = []
    for k, p in enumerate(parts):
        n = shape[k]
        if p is None:
            key.append(slice(None))
        elif isinstance(p, tuple):
            if p[1] is None:
                p = (p[0], n)
            if not 0 <= p[0] <= p[1] <= n:
                raise IndexError(f"slice {p[0]}..{p[1]} is out of range for dim {k} of size {n}")
            key.append(slice(p[0], p[1]))
        else:
            if not 0 <= p < n:
                raise IndexError(f"index {p} is out of range for dim {k} of size {n}")
            key.append(p)
    return tuple(key)


def b_index(x, parts):
    return _b.index(x, index_key(tuple(x.shape), parts))


def b_copy(model):
    import copy
    return copy.deepcopy(model)


class Diverged(ArithmeticError):
    """The training loss became nan or inf: stop now instead of training on garbage."""


def b_step(opt, loss):
    v = _b.b_step(opt, loss)
    n = getattr(opt, "_aileron_steps", 0) + 1
    opt._aileron_steps = n
    if v != v or v in (float("inf"), float("-inf")):
        raise Diverged(f"loss is {v} at step {n} of this optimizer: training diverged")
    return v


def no_grad(f):
    """Evaluate f() without recording gradients (codegen wraps evaluation-only builtins in this)."""
    ctx = getattr(_b, "grad_off", None)
    if ctx is None:
        return f()
    with ctx():
        return f()


# ---------------------------------------------------------------- Result
class Ok:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"ok({_fmt(self.value)})"


class Err:
    __slots__ = ("error",)

    def __init__(self, error):
        self.error = error

    def __repr__(self):
        return f"err({_fmt(self.error)})"


class Propagate(Exception):
    def __init__(self, err: Err):
        self.err = err


def try_(r):
    if isinstance(r, Err):
        raise Propagate(r)
    return r.value


# ---------------------------------------------------------------- printing
def _fmt(x) -> str:
    if x is None:
        return "()"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float):
        return f"{x:.6g}"
    if isinstance(x, str):
        return x
    if _b.is_tensor(x):
        shape, dtype, arr = _b.tensor_parts(x)
        if not shape:
            return _fmt(arr.item())
        import numpy as np
        body = np.array2string(arr, precision=4, threshold=20, edgeitems=3)
        return f"Tensor[{dtype}, {', '.join(map(str, shape))}] {body}"
    return repr(x) if isinstance(x, (Ok, Err)) else str(x)


def b_print(*args) -> None:
    print(*(_fmt(a) for a in args), flush=True)


def b_str(x) -> str:
    return _fmt(x)


def b_int(x) -> int:
    return int(x)


def b_float(x) -> float:
    return float(x)


def b_shape(x) -> str:
    return "[" + ", ".join(map(str, _b.tensor_parts(x)[0])) + "]"


# ---------------------------------------------------------------- capabilities: network and files
def b_http_get(url: str, _allowed: frozenset):
    host = urllib.parse.urlparse(url).hostname
    if host not in _allowed:
        return Err(f'capability denied: host "{host}" is not declared with net("...") in this fn\'s uses clause')
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            return Ok(r.read().decode("utf-8", "replace"))
    except Exception as ex:  # noqa: BLE001 - every failure becomes a value
        return Err(f"{type(ex).__name__}: {ex}")


def api_get(base: str, path: str, params: dict, _allowed: frozenset):
    q = urllib.parse.urlencode({k: (str(v).lower() if isinstance(v, bool) else v) for k, v in params.items()})
    return b_http_get(base.rstrip("/") + path + ("?" + q if q else ""), _allowed)


def b_read_file(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return Ok(f.read())
    except OSError as ex:
        return Err(f"{type(ex).__name__}: {ex}")


def b_read_csv(path: str, cols: int | None = None, header: bool = False):
    """Numeric CSV -> Ok(Tensor[f32, rows, cols]). Every row must have exactly `cols` numbers."""
    import numpy as np
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError as ex:
        return Err(f"cannot read {path}: {ex.strerror or ex}")
    data, first = [], 2 if header else 1
    for n, line in enumerate(lines[1:] if header else lines, start=first):
        if not line.strip():
            continue
        parts = line.split(",")
        if cols is None:             # read_csv(path) without cols: the first data row sets the count
            cols = len(parts)
        if len(parts) != cols:
            return Err(f"{path}:{n}: expected {cols} columns, got {len(parts)}")
        try:
            data.append([float(p) for p in parts])
        except ValueError:
            return Err(f"{path}:{n}: not a number in {line.strip()!r}")
    if not data:
        return Err(f"{path}: no data rows")
    return Ok(from_numpy(np.asarray(data, dtype=np.float32)))  # noqa: F821 - re-exported from the backend


def b_save_model(model, path: str):
    """Weights to an .npz file in PyTorch state_dict naming and layout (torch.load_state_dict can read it)."""
    import numpy as np
    try:
        with open(path, "wb") as f:
            np.savez(f, **_b.state(model))
        return Ok(None)
    except OSError as ex:
        return Err(f"cannot write {path}: {ex.strerror or ex}")


def _dims(shape) -> str:
    return "[" + ", ".join(map(str, shape)) + "]"


def b_load_model(model, path: str, **sizes):
    """A new model of class `model` with the weights in `path`; every name and shape must match."""
    import zipfile
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
    except OSError as ex:
        return Err(f"cannot read {path}: {ex.strerror or ex}")
    except (ValueError, zipfile.BadZipFile):
        return Err(f"{path}: not a weights file written by save_model")
    m = _b.new_model(model, 0, **sizes)
    want = _b.state(m)
    name = model.__name__
    missing, extra = [k for k in want if k not in got], [k for k in got if k not in want]
    if missing or extra:
        parts = ([f"missing {', '.join(missing)}"] if missing else []) + ([f"unexpected {', '.join(extra)}"] if extra else [])
        return Err(f"{path} does not hold a {name}: {'; '.join(parts)}")
    for k, w in want.items():
        if got[k].shape != w.shape:
            return Err(f"{path}: {k} is {_dims(got[k].shape)}, but {name} needs {_dims(w.shape)}")
    _b.set_state(m, got)
    return Ok(m)


def b_write_file(path: str, text: str):
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return Ok(None)
    except OSError as ex:
        return Err(f"{type(ex).__name__}: {ex}")


# ---------------------------------------------------------------- extern: Python functions with Aileron types
class ExternError(RuntimeError):
    """A Python function behind `extern` failed, or returned a value that breaks its declared Aileron type."""


class Extern:
    """One Python file, imported on first use (its folder goes first on sys.path, so its own imports work)."""

    def __init__(self, path: str):
        self.path, self.mod = path, None

    def fn(self, name: str):
        if self.mod is None:
            import importlib.util
            folder = os.path.dirname(self.path)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            spec = importlib.util.spec_from_file_location(
                "aileron_extern_" + os.path.splitext(os.path.basename(self.path))[0], self.path)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
            except Exception as ex:
                raise ExternError(f"importing {os.path.basename(self.path)} failed: {_py_where(ex, self.path)}"
                                  f"{type(ex).__name__}: {ex}") from ex
            self.mod = mod
        return getattr(self.mod, name)


def _py_where(ex: BaseException, path: str) -> str:
    """`lib.py:12: ` for the deepest frame of the traceback inside the extern file (else the deepest frame)."""
    import traceback
    frames = traceback.extract_tb(ex.__traceback__)
    mine = [f for f in frames if os.path.normcase(f.filename) == os.path.normcase(path)] or frames[-1:]
    return f"{os.path.basename(mine[-1].filename)}:{mine[-1].lineno}: " if mine else ""


def _to_py(x):
    if _b.is_tensor(x):
        import numpy as np
        return np.array(_b.tensor_parts(x)[2], copy=True)   # a copy: Python may not change Aileron's tensors
    if isinstance(x, tuple):
        return tuple(_to_py(i) for i in x)
    return x


_NP_KIND = {"f32": "f", "f64": "f", "i64": "iu", "i32": "iu", "bool": "b"}
_NP_FIX = {"f32": "np.float32", "f64": "np.float64", "i64": "np.int64", "i32": "np.int32", "bool": "bool"}


def _describe(v) -> str:
    import numpy as np
    if isinstance(v, np.ndarray):
        return f"an array of {v.dtype} {_dims(v.shape)}"
    return f"a {type(v).__name__}" + (f" of length {len(v)}" if isinstance(v, (tuple, list)) else "")


def _from_py(v, spec, sizes: dict, where: str):
    """Convert a Python value to the Aileron value of type `spec`, or raise TypeError saying what differs."""
    import numpy as np
    if isinstance(spec, tuple) and spec[0] == "T":
        _, dtype, dims = spec
        arr = v if isinstance(v, np.ndarray) else np.asarray(v)
        if arr.dtype.kind not in _NP_KIND[dtype]:
            raise TypeError(f"{where} is {_describe(arr)}, but must hold {dtype} values "
                            f"(return np.asarray(..., dtype={_NP_FIX[dtype]}))")
        if arr.ndim != len(dims):
            raise TypeError(f"{where} is {_describe(arr)}: rank {arr.ndim}, but the declared type has rank {len(dims)}")
        for k, (want, got) in enumerate(zip(dims, arr.shape)):
            if isinstance(want, str):                     # ?R: one run-time size shared within the type
                want = sizes.setdefault(want, got)
            if want is not None and want != got:
                raise TypeError(f"{where} is {_describe(arr)}: dim {k} is {got}, but the declared type needs {want}")
        return from_numpy(np.ascontiguousarray(arr.astype(_NP_FIX[dtype].replace("np.", ""), copy=False)))  # noqa: F821
    if isinstance(spec, tuple) and spec[0] == "Tup":
        if not isinstance(v, (tuple, list)) or len(v) != len(spec[1]):
            raise TypeError(f"{where} is {_describe(v)}, but must be a tuple of {len(spec[1])}")
        return tuple(_from_py(x, s, sizes, f"item {i} of {where}") for i, (x, s) in enumerate(zip(v, spec[1])))
    ok = {"Int": lambda: isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)),
          "Float": lambda: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)),
          "Bool": lambda: isinstance(v, (bool, np.bool_)),
          "Str": lambda: isinstance(v, str),
          "Unit": lambda: v is None}[spec]()
    if not ok:
        raise TypeError(f"{where} is {_describe(v)} ({v!r:.40}), but must be {spec}")
    return {"Int": int, "Float": float, "Bool": bool}.get(spec, lambda x: x)(v)


def call_extern(ext: Extern, name: str, args: list, spec, declared: str):
    """Call a Python function. Exceptions become err(...) when it returns a Result, otherwise they stop the
    program; a returned value that does not match the declared type always stops it (a broken contract)."""
    result = isinstance(spec, tuple) and spec[0] == "Res"
    f = ext.fn(name)
    try:
        out = f(*(_to_py(a) for a in args))
    except Exception as ex:  # noqa: BLE001
        if result:
            return Err(f"{type(ex).__name__}: {ex}")
        raise ExternError(f"{name} ({_py_where(ex, ext.path)}{type(ex).__name__}: {ex})") from ex
    try:
        val = _from_py(out, spec[1] if result else spec, {}, f"the value returned by {name}")
    except TypeError as ex:
        raise ExternError(f"{ex}; {name} is declared to return {declared} "
                          f"(in {os.path.basename(ext.path)})") from None
    return Ok(val) if result else val


def run_main(main) -> None:
    r = main()
    if isinstance(r, Err):
        print(f"error: {_fmt(r.error)}", flush=True)    # the program's own report (stdout); crashes go to stderr
        sys.exit(1)
