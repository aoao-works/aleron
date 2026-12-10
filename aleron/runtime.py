"""Runtime used by generated code: backend selection, Result, capabilities, I/O.

Backend: ALERON_BACKEND=torch|numpy|auto (default auto: torch if it loads, else numpy).
"""
from __future__ import annotations

import math
import os
import sys
import time


class _NoBackend:
    """For a program without tensors: numpy and torch take longer to load than it takes to run."""
    NAME = "none"

    @staticmethod
    def is_tensor(x) -> bool:
        return False


def _load_backend():
    choice = os.environ.get("ALERON_BACKEND", "auto")
    if choice == "none":
        return _NoBackend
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


def b_index_py(x, parts):
    """As Python counts: from the end where a number is negative, and a slice ends where the rows do."""
    shape, key = tuple(x.shape), []
    for k, p in enumerate(parts):
        if p is None:
            key.append(slice(None))
        elif isinstance(p, tuple):
            key.append(slice(*slice(*p).indices(shape[k])))
        else:
            if not -shape[k] <= p < shape[k]:
                raise IndexError(f"index {p} is out of range for dim {k} of size {shape[k]}")
            key.append(p)
    return _b.index(x, tuple(key))


def b_index(x, parts):
    return _b.index(x, index_key(tuple(x.shape), parts))


def replace(xs, new):
    """The list or dict `xs` now holds what `new` holds."""
    if isinstance(xs, dict):
        new = list(new.items())
        xs.clear()
        xs.update(new)
    else:
        xs[:] = new


def index_any(x, parts):
    """x[i] where the checker could not tell what x is."""
    if _b.is_tensor(x):
        return b_index(x, parts)
    k = parts[0]
    return x[k[0]:k[1]] if isinstance(k, tuple) else x[:] if k is None else x[k]


def auto_seed() -> int:
    """Another number every time, the same ones in every run."""
    global _seeds
    _seeds += 1
    return _seeds


_seeds = 1000


def b_copy(model):
    import copy
    return copy.deepcopy(model)


class Diverged(ArithmeticError):
    """The training loss became nan or inf: stop now instead of training on garbage."""


def b_step(opt, loss):
    v = _b.b_step(opt, loss)
    n = getattr(opt, "_aleron_steps", 0) + 1
    opt._aleron_steps = n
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


class Failed(Exception):
    """A Result that is an error where the program needs the value."""


class ValueFailed(Failed, ValueError):
    pass


class FileFailed(Failed, FileNotFoundError):
    pass


class NetFailed(Failed, OSError):
    pass


_KINDS = {"value": ValueFailed, "file": FileFailed, "net": NetFailed}


def need(r, kind):
    if isinstance(r, Err):
        raise _KINDS[kind](_fmt(r.error))
    return r.value


def b_print_text(text) -> None:
    global _flushed
    sys.stdout.write(text)
    now = time.monotonic()
    if now - _flushed > 0.1:
        sys.stdout.flush()
        _flushed = now


def b_print_error(text) -> None:
    sys.stderr.write(text)


def b_default_dict(kind):
    from collections import defaultdict
    kind, _, inner = kind.partition(":")
    make = {"int": int, "float": float, "str": str, "bool": bool, "list": list}.get(kind)
    if make is None:
        make = dict if not inner else lambda: b_default_dict(inner)
    return defaultdict(make)


def b_counter(xs):
    from collections import Counter
    return Counter(xs)


def b_re_findall(pattern, s):
    import re
    return re.findall(pattern, s)


class _Match(list):
    """A match: the list of its groups, the whole one first."""


def _groups(m):
    if m is None:
        return None
    out = _Match([m.group(0), *m.groups()])
    out.at = m.span()
    return out


def b_re_finditer(pattern, s):
    import re
    return [_groups(m) for m in re.finditer(pattern, s)]


def b_re_start(m):
    return m.at[0]


def b_re_end(m):
    return m.at[1]


def b_re_span(m):
    return m.at


def b_re_match(pattern, s, pos=0):
    import re
    return _groups(re.compile(pattern).match(s, pos))


def b_re_fullmatch(pattern, s):
    import re
    return _groups(re.fullmatch(pattern, s))


def b_re_search(pattern, s):
    import re
    return _groups(re.search(pattern, s))


def b_repr(x):
    return _fmt_item(x)


def b_zip_star(xs):
    return list(zip(*xs))


def b_tuple_of(xs):
    return tuple(xs)


def b_re_sub(pattern, to, s):
    import re
    return re.sub(pattern, to, s)


def b_re_split(pattern, s):
    import re
    return re.split(pattern, s)


# ---------------------------------------------------------------- printing
_python = False


def python_style() -> None:
    """The program is written in Python's spelling (`def`, top-level statements): its values print as in Python."""
    global _python
    _python = True


def _fmt(x) -> str:
    if x is None:
        return "None" if _python else "()"
    if isinstance(x, bool):
        return str(x) if _python else "true" if x else "false"
    if isinstance(x, float):
        return repr(float(x)) if _python else f"{x:.6g}"
    if isinstance(x, str):
        return x
    if _b.is_tensor(x):
        shape, dtype, arr = _b.tensor_parts(x)
        if not shape:
            return _fmt(arr.item())
        import numpy as np
        body = np.array2string(arr, precision=4, threshold=20, edgeitems=3)
        return f"Tensor[{dtype}, {', '.join(map(str, shape))}] {body}"
    if isinstance(x, list):
        return "[" + ", ".join(_fmt_item(v) for v in x) + "]"
    if isinstance(x, tuple):
        return "(" + ", ".join(_fmt_item(v) for v in x) + ")"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{_fmt_item(k)}: {_fmt_item(v)}" for k, v in x.items()) + "}"
    return repr(x) if isinstance(x, (Ok, Err)) else str(x)


def _fmt_item(x) -> str:
    """An item inside a list, tuple or dict: strings are quoted so that `["a, b"]` and `["a", "b"]` differ."""
    if isinstance(x, str):
        return repr(x) if _python else '"' + x.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return _fmt(x)


_flushed = 0.0


def out(line: str) -> None:
    """Print a line. Lines written close together are sent together; a slow program's appear as they are made."""
    global _flushed
    sys.stdout.write(line + "\n")
    now = time.monotonic()
    if now - _flushed > 0.1:
        sys.stdout.flush()
        _flushed = now


def unpack(xs, n: int):
    """a, b = line.split(",")"""
    if len(xs) != n:
        raise ValueError(f"{n} names for a list of {len(xs)} items")
    return xs


def b_print(*args) -> None:
    out(" ".join([_fmt(a) for a in args]))


def b_str(x) -> str:
    return _fmt(x)


def b_int(x) -> int:
    return int(x)


def b_float(x) -> float:
    return float(x)


def b_shape(x) -> str:
    return "[" + ", ".join(map(str, _b.tensor_parts(x)[0])) + "]"


# ---------------------------------------------------------------- capabilities: network and files
MAX_BODY = 64_000_000


def _no(path: str, write: bool = False) -> str | None:
    from .guard import check_path
    return check_path(path, write)


def b_http_get(url: str, _allowed: frozenset):
    from . import guard
    no = guard.check_url(url, _allowed)
    if no:
        return Err(no)
    import urllib.request

    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            no = guard.check_url(newurl, _allowed)       # a server may not send the program to another host
            if no:
                raise PermissionError(no)
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    try:
        with urllib.request.build_opener(Redirect).open(url, timeout=15) as r:
            data = r.read(MAX_BODY + 1)
        return Err(f"the answer is longer than {MAX_BODY} bytes") if len(data) > MAX_BODY else Ok(data.decode("utf-8", "replace"))
    except PermissionError as ex:
        return Err(str(ex))
    except Exception as ex:  # noqa: BLE001 - every failure becomes a value
        return Err(f"{type(ex).__name__}: {ex}")


def api_get(base: str, path: str, params: dict, _allowed: frozenset):
    import urllib.parse
    q = urllib.parse.urlencode({k: (str(v).lower() if isinstance(v, bool) else v) for k, v in params.items()})
    return b_http_get(base.rstrip("/") + path + ("?" + q if q else ""), _allowed)


def b_read_file(path: str):
    no = _no(path)
    if no:
        return Err(no)
    try:
        with open(path, encoding="utf-8") as f:
            return Ok(f.read())
    except UnicodeDecodeError:
        return Err(f"UnicodeDecodeError: {path} is not UTF-8 text")
    except OSError as ex:
        return Err(f"{type(ex).__name__}: {ex}")


def b_read_csv(path: str, cols: int | None = None, header: bool | None = None):
    """Numeric CSV -> Ok(Tensor[f32, rows, cols]). Every row must have exactly `cols` numbers."""
    import numpy as np
    no = _no(path)
    if no:
        return Err(no)
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except UnicodeDecodeError:
        return Err(f"cannot read {path}: not UTF-8 text")
    except OSError as ex:
        return Err(f"cannot read {path}: {ex.strerror or ex}")
    if header is None:               # not said: a first line without any number is one
        header = bool(lines) and bool(lines[0].strip()) and not any(_number(p) for p in lines[0].split(","))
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


def _number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def b_tensor(x, dtype=None):
    """A list of numbers, or of rows of numbers: whole numbers become i64, others f32."""
    import numpy as np
    if not _b.is_tensor(x):
        try:
            a = np.asarray(x)
        except ValueError:
            raise ValueError("tensor: the rows of the list have different lengths") from None
        x = _b.from_numpy(a.astype(bool if a.dtype.kind == "b" else np.int64 if a.dtype.kind == "i" else np.float32))
    return x if dtype is None else _b.b_cast(x, dtype)


def b_save_model(model, path: str):
    """Weights to an .npz file in PyTorch state_dict naming and layout (torch.load_state_dict can read it)."""
    import numpy as np
    no = _no(path, True)
    if no:
        return Err(no)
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
    no = _no(path)
    if no:
        return Err(no)
    try:
        with np.load(path, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
    except OSError as ex:
        return Err(f"cannot read {path}: {ex.strerror or ex}")
    except (ValueError, zipfile.BadZipFile):
        return Err(f"{path}: not a weights file written by save_model")
    m = _b.new_model(model, 0, **sizes) if isinstance(model, type) else model
    want = _b.state(m)
    name = type(m).__name__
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
    no = _no(path, True)
    if no:
        return Err(no)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return Ok(None)
    except OSError as ex:
        return Err(f"{type(ex).__name__}: {ex}")


# ---------------------------------------------------------------- extern: Python functions with Aleron types
class ExternError(RuntimeError):
    """A Python function behind `extern` failed, or returned a value that breaks its declared Aleron type."""


class Extern:
    """One Python file, imported on first use (its folder goes first on sys.path, so its own imports work)."""

    def __init__(self, path: str):
        self.path, self.mod = path, None

    def fn(self, name: str):
        if self.mod is None:
            import importlib.util
            folder = os.path.dirname(self.path)
            if folder not in sys.path:
                sys.path.append(folder)      # last: a `random.py` there does not replace Python's own
            spec = importlib.util.spec_from_file_location(
                "aleron_extern_" + os.path.splitext(os.path.basename(self.path))[0], self.path)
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
        return np.array(_b.tensor_parts(x)[2], copy=True)   # a copy: Python may not change Aleron's tensors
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
    """Convert a Python value to the Aleron value of type `spec`, or raise TypeError saying what differs."""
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
    try:
        r = main()
    except Failed as e:
        r = Err(str(e))
    if isinstance(r, Err):
        print(f"error: {_fmt(r.error)}", flush=True)    # the program's own report (stdout); crashes go to stderr
        sys.exit(1)


# ---------------------------------------------------------------- structs, enums, dicts, text
class Record:
    """A value of a `struct`. Subclasses set __ale_fields__ = ((python name, Aleron name), ...); the dunder
    names cannot clash with a field, since codegen renames Aleron names that start with `__`."""
    __slots__ = ()
    __ale_name__ = ""
    __ale_fields__: tuple = ()

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def __eq__(self, other):
        return type(self) is type(other) and all(getattr(self, p) == getattr(other, p) for p, _ in self.__ale_fields__)

    def __hash__(self):
        return hash(tuple(getattr(self, p) for p, _ in self.__ale_fields__))

    def __repr__(self):
        return f"{self.__ale_name__}(" + ", ".join(f"{n}={(_fmt_item if _python else _fmt)(getattr(self, p))}" for p, n in self.__ale_fields__) + ")"


class Variant:
    """A value of an `enum`: the variant's name and its payload."""
    __slots__ = ("tag", "vals")

    def __init__(self, tag: str, vals: tuple):
        self.tag, self.vals = tag, vals

    def __eq__(self, other):
        return isinstance(other, Variant) and self.tag == other.tag and self.vals == other.vals

    def __hash__(self):
        return hash((self.tag, self.vals))

    def __repr__(self):
        return self.tag + ("(" + ", ".join(_fmt(v) for v in self.vals) + ")" if self.vals else "")


def variant(tag: str):
    return lambda *vals: Variant(tag, vals)


def cp(x):
    """A copy that can be updated in place (the values inside are shared)."""
    if isinstance(x, (list, dict)):
        return x.copy()
    if isinstance(x, Record):
        return type(x)(*(getattr(x, p) for p, _ in x.__ale_fields__))
    return x


def dcp(x):
    """A copy that shares no list, dict or struct with `x`."""
    if isinstance(x, list):
        return [dcp(v) for v in x] if x and not isinstance(x[0], (int, float, str)) else x.copy()
    if isinstance(x, dict):
        return {k: dcp(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(dcp(v) for v in x)
    if isinstance(x, Record):
        return type(x)(*(dcp(getattr(x, p)) for p, _ in x.__ale_fields__))
    if isinstance(x, Variant):
        return Variant(x.tag, tuple(dcp(v) for v in x.vals))
    if isinstance(x, Ok):
        return Ok(dcp(x.value))
    return x


def repeat(xs, n):
    """xs * n, with separate copies of the lists and dicts inside."""
    return [dcp(x) for _ in range(n) for x in xs]


def dict_or(d, k, v):
    return d[k] if k in d else v


# ---------------------------------------------------------------- numbers
def m_sqrt(x):
    return math.sqrt(x)


def m_exp(x):
    return math.exp(x)


def m_log(x):
    return math.log(x)


def m_sin(x):
    return math.sin(x)


def m_cos(x):
    return math.cos(x)


def m_mean(xs):
    return sum(xs) / len(xs)


def m_floor(x):
    return math.floor(x)


def m_ceil(x):
    return math.ceil(x)


def m_round(x):
    return float(round(x))


def m_pow(a, b):
    if isinstance(a, int) and b < 0:
        raise ValueError(f"{a} ** {b}: an Int power needs an exponent >= 0")
    return a ** b


def b_pow(x, n):
    out = x
    for _ in range(n - 1):
        out = out * x
    return out


class AssertionFailed(Exception):
    pass


def b_assert(cond, msg="assertion failed"):
    if not cond:
        raise AssertionFailed(msg)


def b_format(x, spec):
    return format(x, spec)


def b_round_to(x, n):
    return round(x, n)


def b_sorted(xs, reverse=False):
    return sorted(xs, reverse=reverse)


def b_str_is_digit(s):
    return s.isascii() and s.isdigit()


def b_str_is_alpha(s):
    return s.isalpha()


def b_ord(s):
    if len(s) != 1:
        raise ValueError(f"ord needs one character, got {s!r}")
    return ord(s)


def b_chr(n):
    return chr(n)


def b_dict_new():
    return {}


def b_dict_put(d, k, v):
    out = dict(d)
    out[k] = v
    return out


def b_dict_get(d, k):
    if k in d:
        return Ok(d[k])
    return Err(f"key {_fmt(k)} not found")


def b_dict_has(d, k):
    return k in d


def b_dict_remove(d, k):
    return {a: b for a, b in d.items() if a != k}


def b_dict_keys(d):
    return list(d.keys())


def b_dict_values(d):
    return list(d.values())


def b_str_split(s, sep):
    if sep == "":
        return s.split()
    return s.split(sep)


def b_str_join(xs, sep):
    return sep.join(xs)


def b_str_trim(s):
    return s.strip()


def b_str_lower(s):
    return s.lower()


def b_str_upper(s):
    return s.upper()


def b_str_contains(s, sub):
    return sub in s


def b_str_starts_with(s, prefix):
    return s.startswith(prefix)


def b_str_ends_with(s, suffix):
    return s.endswith(suffix)


def b_str_replace(s, old, new):
    return s.replace(old, new) if old else s


def b_str_find(s, sub):
    return s.find(sub)


def b_str_slice(s, start, end):
    n = len(s)
    start, end = max(0, min(start, n)), max(0, min(end, n))
    return s[start:end] if start < end else ""


def b_str_lines(s):
    return s.splitlines()


def b_parse_int(s):
    try:
        return Ok(int(s.strip()))
    except ValueError:
        return Err(f"not an integer: {s!r}")


def b_parse_float(s):
    try:
        v = float(s.strip())
    except ValueError:
        return Err(f"not a number: {s!r}")
    return Ok(v)
