"""A program in Python that goes beyond the Python Aleron knows (`yield`, `json`, inheritance, ...).

Aleron does not refuse it: it checks what can be checked without knowing every type, and runs it with Python, fenced in
(guard.py). What is checked:

  safety     everything in pysafe.py: no processes, no network, no secrets, no code built at run time
  names      a name nobody defined (E0101), a value nobody reads (W0108)
  calls      too many, missing or unknown arguments of the program's own functions and classes (E0202)
  attributes `self.x` that the class never sets (E0101)
  PyTorch    shapes, dtypes and method, as `aleron from-python` checks them
"""
from __future__ import annotations

import ast
import builtins
import importlib.util
import os
import symtable
import sys

from . import trees
from .diagnostics import Diag

_OWN = {"__name__", "__file__", "__doc__", "__builtins__", "__spec__", "__package__", "__annotations__"}


def check(src: str, path: str | None, imports_all=False, torch=True) -> list | None:
    """What is wrong with this Python program, but what its lines waive (`# aleron: ignore[CODE]`)."""
    found = look(src, path, imports_all, torch)
    if found is None:
        return None
    from .diagnostics import waived
    return waived(found, src)


def look(src: str, path: str | None, imports_all=False, torch=True) -> list | None:
    """What is wrong with this Python program; None if it is not Python at all. imports_all: it must import what it uses.
    torch: also what `aleron from-python` finds in it."""
    tree = None
    try:
        tree = trees.parse(src)
        table = symtable.symtable(src, path or "<main>", "exec")
        if imports_all:             # what only the compiler finds: `case x:` before another, a `return` that is in no function
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compile(src, path or "<main>", "exec", dont_inherit=True)
    except SyntaxError as ex:
        return [Diag("E0001", ex.msg, ex.lineno or 1, ex.offset or 1)] if imports_all and tree else None
    except ValueError:
        return None
    from . import given
    from .guard import allowed_hosts
    from .pysafe import safety_checks, safety_tree
    lacks = [] if imports_all else given.missing(src, tree)
    if lacks:                       # what it uses without importing it
        unsafe = safety_checks("; ".join(lacks) + "\n" + src, allowed_hosts())
        for d in unsafe:
            d.line -= 1
    else:
        unsafe = []
    unsafe = unsafe or ([here(d, f, path) for f, d in safety_tree([path], allowed_hosts())] if path else
                        safety_checks(src, allowed_hosts()))
    whole = given.program(src) if lacks else tree
    known = {n for text in lacks for n in given.gives(text)}
    from . import unset
    if unsafe:                      # (the shapes of a PyTorch program are found by running a part of it)
        out = names(tree, table, known) + calls(tree) + attributes(tree) + unset.find(tree)
        return sorted(unsafe + out + types(whole, path, {(d.line, d.code) for d in out}), key=lambda d: (d.line, d.col))
    out = names(tree, table, known) + calls(tree) + attributes(tree) + unset.find(tree)
    for look in (lost, keys, endless, options, numpy, modules, messages):
        try:
            out += look(tree)
        except Exception:                           # a fault of the checker is not one of the program
            if os.environ.get("ALERON_STRICT"):
                raise
    out += types(whole, path, {(d.line, d.code) for d in out})
    if torch and path and any(m == "torch" or m.startswith("torch.") for m in imports(tree)):
        told = {(d.line, d.code) for d in out}
        shapes = any(d.code[:3] == "E03" for d in out)
        out += [d for d in pytorch(path) if (d.line, d.code) not in told and not (d.code[:3] == "E03" and (
            d.line in expected(tree) or shapes and made_up(d.msg, src)))]
    return sorted(out, key=lambda d: (d.line, d.col))


def made_up(msg: str, src: str) -> bool:
    """Does the message name what the program does not (`self.l2` of the model the translation made of a Sequential)?"""
    import re
    return any(w not in src for x in re.findall(r"`([^`]*)`", msg) for w in re.findall(r"[A-Za-z_][\w.]*", x.split(" ")[0]))


def expected(tree) -> set:
    """The lines whose errors the program is ready for."""
    out = set()
    for n in trees.walk(tree):
        if isinstance(n, ast.Try) and any(h.type is None or any(x in trees.text(h.type) for x in ("RuntimeError", "Exception", "ValueError"))
                                          for h in n.handlers) or isinstance(n, ast.With) and any(
                x in trees.text(w.context_expr) for w in n.items for x in ("raises(", "suppress(", "assertRaises")):
            out.update(range(n.lineno, (n.body[-1].end_lineno or n.lineno) + 1))
    return out


def options(tree) -> list:
    """`args.x`, where no `add_argument` of the program makes an `x`."""
    names, parsed, makers, stored = {"_get_kwargs", "_get_args"}, [], 0, set()
    for n in trees.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            last = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if last == "ArgumentParser":
                makers += 1
                if any(k.arg in (None, "parents", "argument_default") for k in n.keywords):
                    return []
            elif last == "add_argument":
                texts = [a.value if isinstance(a, ast.Constant) else None for a in n.args]
                dest = next((k.value for k in n.keywords if k.arg == "dest"), None)
                if dest is not None:
                    texts = [getattr(dest, "value", None)]
                if not texts or not all(isinstance(t, str) for t in texts) or any(k.arg is None for k in n.keywords):
                    return []
                name = next((t for t in texts if t[:2] == "--"), texts[0])
                names.add(name.lstrip("-").replace("-", "_") if name[:1] == "-" else name)
            elif last in ("add_subparsers", "set_defaults", "parse_known_args", "Namespace", "setattr", "add_parser"):
                return []
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and \
                n.value.func.attr == "parse_args":
            parsed += n.targets
        elif isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load):
            stored.add(n.attr)
    if makers != 1 or len(parsed) != 1 or not isinstance(parsed[0], ast.Name):
        return []
    var, out, places = parsed[0].id, [], [tree]
    for place in places:
        for n in own(place):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                a = n.args
                if var not in {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg)))} and not any(
                        isinstance(x, ast.Name) and x.id == var and not isinstance(x.ctx, ast.Load) and x is not parsed[0] for x in trees.walk(n)):
                    places.append(n)
            elif isinstance(n, ast.Name) and n.id == var and not isinstance(n.ctx, ast.Load) and n is not parsed[0]:
                return []
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == var and n.attr not in names | stored and \
                    n.attr[:2] != "__":
                out.append(Diag("E0101", f"`{var}` has no `{n.attr}`", n.lineno, n.col_offset + 1, fix=suggest(n.attr, names)))
            elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == var:
                out.append(Diag("E0201", f"`{var}` has no items", n.lineno, n.col_offset + 1, fix=f"{var}.name"))
    return out


def own(place):
    """What is in here, without what is in the functions in here."""
    todo = list(trees.children(place))
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            todo += trees.children(n)


NUMPY = frozenset("""abs absolute add all allclose amax amin angle any append apply_along_axis apply_over_axes arange arccos arccosh arcsin arcsinh arctan
    arctan2 arctanh argmax argmin argpartition argsort argwhere around array array2string array_equal array_split array_str asanyarray asarray
    ascontiguousarray astype atleast_1d atleast_2d atleast_3d average bartlett base_repr binary_repr bincount bitwise_and bitwise_not bitwise_or
    bitwise_xor blackman block bool bool_ broadcast broadcast_arrays broadcast_to bytes_ cbrt ceil char choose clip column_stack complex128 complex64
    complexfloating compress concat concatenate conj conjugate convolve copy copysign copyto corrcoef correlate cos cosh count_nonzero cov cross cumprod
    cumsum datetime64 datetime_as_string deg2rad degrees delete diag diag_indices diagflat diagonal diff digitize divide divmod dot double dsplit dstack
    dtype dtypes e ediff1d einsum einsum_path ellipsis empty empty_like equal errstate euler_gamma exceptions exp exp2 expand_dims expm1 eye fabs fft
    fill_diagonal finfo flatiter flatnonzero flip fliplr flipud float16 float32 float64 float_power floating floor floor_divide fmax fmin fmod
    frexp frombuffer fromfile fromfunction fromiter fromstring full full_like gcd generic genfromtxt geomspace get_printoptions gradient greater
    greater_equal hamming hanning heaviside histogram histogram2d histogram_bin_edges histogramdd hsplit hstack hypot i0 identity iinfo imag indices
    inexact inf inner insert int16 int32 int64 int8 int_ integer interp intersect1d intp invert isclose iscomplex iscomplexobj isfinite isin isinf isnan
    isreal isscalar issubdtype ix_ kaiser kron lcm ldexp left_shift less less_equal lexsort lib linalg linspace load loadtxt log log10 log1p log2
    logaddexp logical_and logical_not logical_or logical_xor logspace longdouble ma mask_indices matmul matrix max maximum may_share_memory mean median
    memmap meshgrid mgrid min minimum mod modf moveaxis multiply nan nan_to_num nanargmax nanargmin nancumsum nanmax nanmean nanmedian nanmin
    nanpercentile nanprod nanquantile nanstd nansum nanvar ndarray ndenumerate ndim ndindex nditer negative newaxis nextafter nonzero not_equal number
    object_ ogrid ones ones_like outer packbits pad partition percentile pi piecewise place poly poly1d polyadd polyder polyfit polyint polymul
    polynomial polyval positive power printoptions prod promote_types ptp put put_along_axis quantile r_ rad2deg radians random ravel ravel_multi_index
    real reciprocal remainder repeat require reshape resize result_type right_shift rint roll rollaxis roots rot90 round s_ save savetxt savez
    savez_compressed searchsorted select set_printoptions setdiff1d shape sign signbit signedinteger sin sinc sinh size sort split sqrt square squeeze
    stack std str_ strings subtract sum swapaxes take take_along_axis tan tanh tensordot testing tile timedelta64 trace transpose trapezoid tri tril
    tril_indices triu triu_indices true_divide trunc typing ufunc uint16 uint32 uint64 uint8 union1d unique unpackbits unravel_index unsignedinteger
    unstack unwrap vander var vdot vectorize void vsplit vstack where zeros zeros_like c_ __version__""".split())


def numpy(tree) -> list:
    """Names that NumPy does not have, and the sizes of an array as several arguments."""
    at = {a.asname or "numpy" for n in trees.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name == "numpy"}
    if not at or any(isinstance(n, ast.Name) and n.id in at and not isinstance(n.ctx, ast.Load) for n in trees.walk(tree)):
        return []
    out, real = [], None
    for n in trees.walk(tree):
        if isinstance(n, ast.Call) and n.args and trees.text(n.func).endswith((".random.rand", ".random.randn")) and trees.text(n.func).split(".")[0] in at and \
                isinstance(n.args[0], (ast.Tuple, ast.List)):
            last = n.func.attr
            out.append(Diag("E0202", f"`{last}` takes the sizes one by one", n.lineno, n.col_offset + 1, fix=f"{last}({', '.join(map(trees.text, n.args[0].elts))})"))
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in at and isinstance(n.ctx, ast.Load) and n.attr not in NUMPY:
            if real is None:
                real = library("numpy")
            if real and not hasattr(real, n.attr) and n.attr not in ("float128", "float96", "complex256", "complex192") and importlib.util.find_spec(f"numpy.{n.attr}") is None:
                out.append(Diag("E0101", f"numpy has no `{n.attr}`", n.lineno, n.col_offset + 1, fix=suggest(n.attr, dir(real))))
        elif isinstance(n, ast.Call) and isinstance(f := n.func, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in at:
            two = n.args[1] if len(n.args) > 1 else None
            if f.attr in ("zeros", "ones", "empty") and isinstance(two, ast.Constant) and type(two.value) is int:
                out.append(Diag("E0202", f"`{f.attr}` takes the sizes as one tuple", n.lineno, n.col_offset + 1,
                                fix=f"{f.value.id}.{f.attr}(({', '.join(map(trees.text, n.args))}))"))
            elif f.attr in ("concatenate", "vstack", "hstack", "stack") and len(n.args) > 1 and not isinstance(two, ast.Constant) and (
                    f.attr != "concatenate" and f.attr != "stack" or isinstance(two, ast.Call) and trees.text(two.func).split(".")[0] in at):
                out.append(Diag("E0202", f"`{f.attr}` takes the arrays as one list", n.lineno, n.col_offset + 1, fix=f"{f.value.id}.{f.attr}([{', '.join(map(trees.text, n.args))}])"))
            elif f.attr in ("array", "asarray") and isinstance(two, ast.List) and two.elts and all(
                    isinstance(x, (ast.List, ast.UnaryOp)) or isinstance(x, ast.Constant) and type(x.value) in (int, float) for x in two.elts):
                out.append(Diag("E0202", f"`{f.attr}` takes the rows as one list", n.lineno, n.col_offset + 1, fix=f"{f.value.id}.{f.attr}([[...], [...]])"))
    return out


def modules(tree) -> list:
    """A model that takes its layers before it is one, an optimizer that has nothing to optimize."""
    if not any(m.split(".")[0] == "torch" for m in imports(tree)):
        return []
    out = []
    for n in trees.walk(tree):
        if isinstance(n, ast.ClassDef) and any(trees.text(b) in ("nn.Module", "torch.nn.Module") for b in n.bases):
            for f in n.body:
                if isinstance(f, ast.FunctionDef) and f.name == "__init__" and "__init__" not in "".join(map(trees.text, f.body)):
                    s = next((s for s in trees.walk(f) if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Attribute) and isinstance(
                        s.value, ast.Call) and trees.text(s.value.func).startswith(("nn.", "torch.nn."))), None)
                    if s:
                        out.append(Diag("E0202", "the layers come before `super().__init__()`", s.lineno, s.col_offset + 1, fix="super().__init__()"))
        elif isinstance(n, ast.Call) and not n.args and trees.text(n.func).startswith(("torch.optim.", "optim.")) and \
                trees.text(n.func).split(".")[-1] in ("Adam", "AdamW", "SGD", "RMSprop", "Adagrad") and not any(k.arg in (None, "params") for k in n.keywords):
            out.append(Diag("E0202", f"`{n.func.attr}` needs the parameters", n.lineno, n.col_offset + 1, fix=f"{n.func.attr}(model.parameters(), ...)"))
    return out


def messages(tree) -> list:
    """`e.message`, which no exception of Python has."""
    std, out = None, []
    for h in trees.walk(tree):
        if not isinstance(h, ast.ExceptHandler) or not h.name or h.type is None:
            continue
        for n in (x for s in h.body for x in trees.walk(s)):
            if isinstance(n, ast.Attribute) and n.attr == "message" and isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name) and n.value.id == h.name:
                if std is None:
                    std = all(m.split(".")[0] in sys.stdlib_module_names for m in imports(tree)) and not any(
                        isinstance(x, ast.Attribute) and x.attr == "message" and not isinstance(x.ctx, ast.Load) or isinstance(x, ast.Constant) and x.value == "message" or
                        isinstance(x, (ast.FunctionDef, ast.AnnAssign)) and "message" in (getattr(x, "name", ""), getattr(getattr(x, "target", None), "id", ""))
                        for x in trees.walk(tree))
                if std and all(isinstance(getattr(builtins, trees.text(t), None), type) for t in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type])):
                    out.append(Diag("E0101", "an exception has no `message`", n.lineno, n.col_offset + 1, fix=f"str({h.name})"))
    return out


def library(name: str):
    """A module that is installed, unless a file of the program has its name."""
    import os
    try:
        spec = importlib.util.find_spec(name)
        if spec is None or "site-packages" not in (spec.origin or "") and "dist-packages" not in (spec.origin or "") or within(spec.origin):
            return False
        return importlib.import_module(name)
    except Exception:
        return False


def within(path: str) -> bool:
    """Is it a file of the working folder, and not of Python's own?"""
    import os
    import sys
    here, path = os.path.realpath("."), os.path.realpath(path)
    return path.startswith(here + os.sep) and not path.startswith(os.path.realpath(sys.prefix) + os.sep)


def lost(tree) -> list:
    """A function whose value is used, and whose last line works something out that nobody gets: no `return`."""
    empty = {n.name for n in trees.walk(tree) if isinstance(n, ast.FunctionDef) and not n.decorator_list and isinstance(n.body[0], ast.Pass)}
    alone = {id(n.value.func) for n in trees.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)}
    used = {n.id if isinstance(n, ast.Name) else n.attr for n in trees.walk(tree) if isinstance(n, (ast.Name, ast.Attribute)) and id(
        n) not in alone}
    out = []
    names = [n.name for n in trees.walk(tree) if isinstance(n, ast.FunctionDef)]
    if any(isinstance(n, ast.ClassDef) and n.name not in used for n in trees.walk(tree)):
        empty = set()                    # a class for others to build on
    for n in trees.walk(tree):
        if isinstance(n, ast.Call) and id(n.func) not in alone and isinstance(n.func, (ast.Name, ast.Attribute)):
            name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func.value, ast.Name) and n.func.value.id == "self" else ""
            if name in empty and names.count(name) == 1:
                empty.discard(name)
                out.append(Diag("E0201", f"`{name}` gives nothing back: there is nothing in it but `pass`", n.lineno, n.col_offset + 1))
        if isinstance(n, ast.FunctionDef) and n.name in used and isinstance(s := n.body[-1], ast.Expr) and isinstance(s.value, (
                ast.Compare, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.IfExp, ast.JoinedStr, ast.List, ast.Tuple, ast.Dict, ast.Name)):
            out.append(Diag("E0201", f"`{n.name}` gives nothing back: its last line has no `return`", s.lineno, s.col_offset + 1,
                            fix="write `return` in front of it"))
    return out


QUIET_CALLS = set("""print len range int float str min max abs sum sorted round enumerate zip list dict set tuple isinstance divmod bool repr ord chr
    append add extend format join strip split lower upper items keys values get startswith endswith replace count copy insert setdefault
    update discard write flush""".split())


def endless(tree) -> list:
    """`while i < n:` where nothing in the loop changes `i` or `n`, and nothing leaves it."""
    out: list = []
    shared: set | None = None
    for w in trees.walk(tree):
        if w.__class__ is not ast.While or w.orelse:
            continue
        cond, ordered = set(), False
        for n in trees.walk(w.test):
            c = n.__class__
            if c is ast.Name:
                cond.add(n.id)
            elif c is ast.Compare:
                ordered = all(o.__class__ in (ast.Lt, ast.LtE, ast.Gt, ast.GtE) for o in n.ops)
                if not ordered:
                    break
            elif c is ast.Call:
                if not (n.func.__class__ is ast.Name and n.func.id == "len" and len(n.args) == 1 and n.args[0].__class__ is ast.Name):
                    ordered = False
                    break
            elif not isinstance(n, (ast.Constant, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.Load)):
                ordered = False
                break
        cond.discard("len")
        if not ordered or not cond or not leaves_not(w, cond):
            continue
        if shared is None:
            shared = {x for n in trees.walk(tree) if isinstance(n, (ast.Global, ast.Nonlocal)) for x in n.names}
        if not cond & shared:
            out.append(Diag("E0104", "this loop never ends: nothing in it changes " + ", ".join(f"`{n}`" for n in sorted(cond)),
                            w.lineno, w.col_offset + 1))
    return out


def leaves_not(loop, cond: set) -> bool:
    """Does nothing in the loop change one of these names or end the loop?"""
    if not loop.body or any(loop.body[0].__class__ is x for x in (ast.Pass,)) and len(loop.body) == 1:
        return False                         # (it waits for another thread)
    lens = {n.args[0].id for n in trees.walk(loop.test) if n.__class__ is ast.Call}
    todo = [(s, 0) for s in loop.body]
    while todo:
        n, deep = todo.pop()
        if isinstance(n, (ast.Return, ast.Raise, ast.Yield, ast.YieldFrom, ast.Await, ast.Try, ast.Assert, ast.With, ast.AsyncWith, ast.AsyncFor,
                          ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.Import, ast.ImportFrom, ast.Match, ast.Attribute)) \
                and not (n.__class__ is ast.Attribute and n.attr in QUIET_CALLS) or n.__class__ is ast.Break and not deep:
            return False
        if n.__class__ is ast.Name and (n.ctx.__class__ is not ast.Load and n.id in cond or n.id in lens):
            return False
        if n.__class__ is ast.Call and (n.func.id if n.func.__class__ is ast.Name else n.func.attr if n.func.__class__ is ast.Attribute else "") \
                not in QUIET_CALLS:
            return False
        if isinstance(n, (ast.For, ast.While)):
            todo += [(x, deep + 1) for x in n.body] + [(x, deep) for x in n.orelse] + [(x, deep) for x in (
                (n.test,) if n.__class__ is ast.While else (n.target, n.iter))]
        else:
            todo += [(x, deep) for x in ast.iter_child_nodes(n)]
    return True


FROM_OUTSIDE = {"json", "csv", "pickle", "marshal", "shelve", "configparser", "tomllib", "yaml", "sqlite3", "argparse", "string",
                "plistlib", "xml", "requests", "urllib", "http", "dataclasses", "typing", "ast", "inspect", "struct", "re"}


def keys(tree) -> list:
    """c["misses"] += 1, where nothing in the program ever puts "misses" into a dict: c is made by a literal that has
    the other keys that the program reads from it."""
    if any(m.split(".")[0] in FROM_OUTSIDE for m in imports(tree)):
        return []
    read: dict = {}                          # variable -> key -> the first place that reads it
    slices, loose, texts, made = set(), set(), [], []
    changed = {id(n.target) for n in trees.walk(tree) if isinstance(n, ast.AugAssign)}
    for n in trees.walk(tree):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            fixed = isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)
            if fixed and (isinstance(n.ctx, ast.Load) or id(n) in changed):
                slices.add(id(n.slice))
                read.setdefault(n.value.id, {}).setdefault(n.slice.value, n)
            elif not fixed and not isinstance(n.ctx, ast.Load):
                loose.add(n.value.id)        # c[k] = 1: any key
        elif isinstance(n, ast.Dict) and len(n.keys) > 1:
            if any(k is None for k in n.keys):
                return []                    # {**a, ...}
            made.append({k.value for k in n.keys if isinstance(k, ast.Constant)})
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == "dict" and (n.args or n.keywords) or isinstance(f, ast.Attribute) and f.attr == "update":
                return []
        elif isinstance(n, ast.DictComp):
            return []
    for n in trees.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in slices:
            texts.append(n.value)
    out = []
    for v, ks in read.items():
        if v in loose:
            continue
        for k, n in ks.items():
            others = ks.keys() - {k}
            if len(others) > 1 and not any(k in t for t in texts) and any(others <= m for m in made):
                out.append(Diag("E0101", f"nothing puts {k!r} into `{v}`", n.lineno, n.col_offset + 1))
    return out


def here(d: Diag, file: str, path: str) -> Diag:
    """A problem of a file that the program imports, told at the top of the program."""
    if file != path:
        d.msg, d.line, d.col = f"{file}:{d.line}: {d.msg}", 1, 1
    return d


def types(tree, path: str | None, known=frozenset(), implicit=False) -> list:
    """What following the program with kinds of values finds (pytypes.py), without what is already known."""
    from . import pytypes
    import os
    files = [f.rsplit(".", 1)[0] for at in (os.path.dirname(os.path.abspath(path)), os.getcwd()) for f in os.listdir(at)] if (
        path and (os.path.exists(path) or os.path.basename(path) == "-c.py")) else []
    try:
        return [d for d in pytypes.find(tree, files, implicit) if (d.line, d.code) not in known]
    except Exception:                           # a fault of the checker is not one of the program
        if os.environ.get("ALERON_STRICT"):
            raise
        return []


def imports(tree) -> set:
    out = set()
    for n in trees.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
    return out


UNTRANSLATED: list = []      # (line, why) of the last program `pytorch` could not translate: its data-flow checks did not run


def pytorch(path: str) -> list:
    """The findings of `aleron from-python`, unless it cannot read the program (then UNTRANSLATED says where)."""
    UNTRANSLATED.clear()
    import contextlib
    import io
    import json
    import os
    import tempfile
    from types import SimpleNamespace
    from . import diagnostics, guard
    from .cli import cmd_from_python
    out, files = io.StringIO(), list(diagnostics.FILES)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
        try:
            cmd_from_python(SimpleNamespace(file=path, json=True, output=os.path.join(tmp, "out.ale"), fallback=False,
                                            allow_net=sorted(guard.allowed_hosts() - guard.LOOPBACK)))
        except Exception as ex:                  # a fault of the translator is not one of the program
            if os.environ.get("ALERON_STRICT"):
                raise
            UNTRANSLATED.append((0, f"the translator failed: {type(ex).__name__}"))
            return []
        finally:
            diagnostics.FILES[:] = files
    try:
        found = json.loads(out.getvalue())["diagnostics"]
    except (ValueError, KeyError):               # X0001: it cannot be translated
        import re
        m = re.search(r":(\d+)\S* X0001 cannot translate: (.*?)(?:; fix: .*)?$", out.getvalue().strip(), re.S)
        UNTRANSLATED.append((int(m[1]), m[2]) if m else (0, "the program cannot be translated"))
        return []
    return [Diag(d["code"], d["msg"], d["line"], d["col"], d.get("expected"), d.get("got"), d.get("fix"))
            for d in found if d["code"][0] != "E" or d["code"][:3] in ("E03", "E06", "E07") and not (      # (Python has other kinds)
                d["msg"].startswith("reshape") and "?" in str(d.get("got")))]


def suggest(name: str, known) -> str | None:
    import difflib
    near = difflib.get_close_matches(name, list(known), 1, 0.7)
    return f"did you mean `{near[0]}`?" if near else None


def names(tree, table, given=frozenset()) -> list:
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in trees.walk(tree)):
        return []
    maybe = {x.id for n in trees.walk(tree) if isinstance(n, ast.Try) and any(
        "NameError" in trees.text(h.type) for h in n.handlers if h.type is not None) for s in n.body for x in trees.walk(s) if isinstance(x, ast.Name)}
    known = set(dir(builtins)) | _OWN | given | maybe | {n.target.id for n in trees.walk(tree) if isinstance(n, ast.NamedExpr)}
    tables, noted = [table], {}
    for t in tables:
        tables += t.get_children()
        if str(t.get_type()).endswith("class"):           # what the annotations of a class see
            own = {s.get_name() for s in t.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
            noted.update((c.get_id(), own) for c in t.get_children() if "annotation" in str(c.get_type()).lower())
        for s in t.get_symbols():
            if (t is table or s.is_declared_global()) and (s.is_assigned() or s.is_imported() or s.is_namespace()):
                known.add(s.get_name())
    only, loose = comprehended(tree)
    known -= only - set(dir(builtins)) - _OWN - given
    unknown = set()
    for t in tables:
        for s in t.get_symbols():
            if s.is_referenced() and s.get_name() not in known and s.get_name() not in noted.get(t.get_id(), ()) and (s.get_name() not in only if t is table else s.is_global()):
                unknown.add(s.get_name())
    if any(isinstance(n, ast.Name) and n.id in ("globals", "exec", "vars") or isinstance(n, ast.Attribute) and n.attr == "_convert_" or
           isinstance(n, ast.FunctionDef) and n.name == "__getattr__" for n in trees.walk(tree)):
        unknown, loose = set(), []              # a program that makes names
    out, told = [], set()
    uses = sorted((n for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)),
                  key=lambda n: (n.lineno, n.col_offset))
    defined = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for n in uses:
        if n.id in unknown - told and not local(tree, n) and (n.id not in only or scopes(tree, n)):
            told.add(n.id)
            out.append(Diag("E0101", f"unknown name `{n.id}`", n.lineno, n.col_offset + 1,
                            fix=suggest(n.id, (known | defined) - set(dir(builtins)) - {n.id})))
    for n in loose:
        if n.id not in known | told:
            told.add(n.id)
            out.append(Diag("E0101", f"unknown name `{n.id}`", n.lineno, n.col_offset + 1, fix=suggest(n.id, known - set(dir(builtins)))))
    for t in tables:
        if t.get_type() == "function" or str(t.get_type()).lower().endswith("function"):
            out += unused(tree, t)
    return out


def comprehended(tree) -> tuple:
    """The module's names that only a comprehension has, and the uses of such a name outside of it: the symbol table
    of Python 3.12 and later counts them as variables of the function that the comprehension is in."""
    loose: list = []

    def look(scope, around):
        real, own, loads = set(), set(), []
        a = getattr(scope, "args", None)
        for x in (*a.args, *a.posonlyargs, *a.kwonlyargs, a.vararg, a.kwarg) if a else ():
            if x:
                real.add(x.arg)
        inner = []

        def visit(n, inside):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                real.add(n.name)
                for x in n.decorator_list:
                    visit(x, inside)
                if isinstance(n, ast.ClassDef):
                    for x in n.body:
                        (inner.append(x) if isinstance(x, ast.FunctionDef) else None)
                else:
                    inner.append(n)
                return
            if isinstance(n, ast.Lambda):
                return
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                visit(n.generators[0].iter, inside)
                mine = {x.id for g in n.generators for x in trees.walk(g.target) if isinstance(x, ast.Name)}
                own.update(mine)
                for x in [*(g.iter for g in n.generators[1:]), *(x for g in n.generators for x in g.ifs),
                          *([n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt])]:
                    visit(x, inside | mine)
                return
            if isinstance(n, ast.Name):
                if isinstance(n.ctx, ast.Load):
                    if n.id not in inside:
                        loads.append(n)
                else:
                    real.add(n.id)
                return
            for x in getattr(n, "names", ()) if isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)) else ():
                real.add(x if isinstance(x, str) else (x.asname or x.name).split(".")[0])
            for f in ("name", "rest"):
                if isinstance(getattr(n, f, None), str):
                    real.add(getattr(n, f))
            for x in trees.children(n):
                visit(x, inside)

        for s in scope.body:
            visit(s, frozenset())
        only = own - real
        loose.extend(n for n in loads if n.id in only and n.id not in around)
        for f in inner:
            look(f, around | (real if scope is not tree else set()))
        return only

    return look(tree, frozenset()), sorted(loose, key=lambda n: (n.lineno, n.col_offset))


def scopes(tree, n):
    """The functions around a node, the innermost last."""
    return [f for f in trees.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            and f.lineno <= n.lineno <= (f.end_lineno or f.lineno)
            and (f.lineno, f.col_offset) <= (n.lineno, n.col_offset)]


def local(tree, n) -> bool:
    """Is this use of a name that some other function lacks one of a variable of its own function?"""
    for f in scopes(tree, n):
        a = f.args
        if n.id in {x.arg for x in (*a.args, *a.posonlyargs, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg)))}:
            return True
        if any(isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) and x.id == n.id
               or isinstance(x, ast.FunctionDef) and x is not f and x.name == n.id
               or isinstance(x, ast.ExceptHandler) and x.name == n.id for x in trees.walk(f)):
            return True
    return False


def unused(tree, t) -> list:
    out = []
    inner = list(t.get_children())          # (a variable that a function inside reads)
    for x in inner:
        inner += x.get_children()
    read = {s.get_name() for x in inner for s in x.get_symbols() if s.is_free()}
    gone = {s.get_name() for s in t.get_symbols()
            if s.is_local() and s.is_assigned() and not s.is_referenced() and not s.is_parameter()
            and s.get_name() not in read and not s.is_namespace() and not s.is_imported() and not s.get_name().startswith("_")}
    if not gone:
        return out
    f = next((f for f in trees.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == t.get_name()
              and f.lineno == t.get_lineno()), None)
    if f is not None:               # (symtable overlooks what only a comprehension reads)
        gone -= {n.id for n in trees.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    for n in trees.walk(f) if f is not None else ():
        x = n.targets[0] if isinstance(n, ast.Assign) and len(n.targets) == 1 else None
        if isinstance(x, ast.Name) and x.id in gone:
            gone.discard(x.id)
            out.append(Diag("W0108", f"`{x.id}` is never read", x.lineno, x.col_offset + 1,
                            fix=f"use it, or name it `_{x.id}`"))
    return out


def once(tree) -> dict:
    """The functions and classes that are defined once, at the top of the file, and whose name means nothing else."""
    out, seen = {}, set()
    for n in trees.walk(tree):
        bound = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound = [n.name]
        elif isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            bound = [n.id]
        elif isinstance(n, ast.arg):
            bound = [n.arg]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound = [(a.asname or a.name).split(".")[0] for a in n.names]
        for b in bound:
            if b in seen:
                out[b] = None
            else:
                seen.add(b)
                out[b] = n if n in tree.body and isinstance(n, (ast.FunctionDef, ast.ClassDef)) else None
    return {k: v for k, v in out.items() if v is not None}


def calls(tree) -> list:
    out = []
    fns = once(tree)
    for n in trees.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Name) or n.func.id not in fns:
            continue
        f, skip = fns[n.func.id], 0
        if isinstance(f, ast.ClassDef):
            if f.bases or f.keywords or f.decorator_list:
                continue
            f, skip = next((m for m in f.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None), 1
            if f is None:
                continue
        why = None if f.decorator_list else mismatch(f.args, skip, n)
        if why:
            out.append(Diag("E0202", f"`{n.func.id}` {why}", n.lineno, n.col_offset + 1))
    for c in fns.values():              # self.method(...)
        if not isinstance(c, ast.ClassDef) or c.bases:
            continue
        own = {}
        for m in c.body:
            if isinstance(m, ast.FunctionDef):
                own[m.name] = None if m.name in own or m.decorator_list else m
        for n in trees.walk(c):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                    and n.func.value.id == "self" and own.get(n.func.attr) is not None:
                why = mismatch(own[n.func.attr].args, 1, n)
                if why:
                    out.append(Diag("E0202", f"`self.{n.func.attr}` {why}", n.lineno, n.col_offset + 1))
    return out


def mismatch(a: ast.arguments, skip: int, call: ast.Call) -> str | None:
    if any(isinstance(x, ast.Starred) for x in call.args) or any(k.arg is None for k in call.keywords):
        return None
    pos = [x.arg for x in (*a.posonlyargs, *a.args)][skip:]
    only = [x.arg for x in a.kwonlyargs]
    if len(call.args) > len(pos) and a.vararg is None:
        return f"takes {len(pos)} argument(s), got {len(call.args)}"
    given = set(pos[:len(call.args)])
    for k in call.keywords:
        if k.arg not in pos + only and a.kwarg is None:
            return f"has no parameter `{k.arg}`"
        given.add(k.arg)
    free = set(pos[len(pos) - len(a.defaults):] if a.defaults else []) | {
        x for x, d in zip(only, a.kw_defaults) if d is not None}
    missing = [x for x in pos + only if x not in given | free]
    return f"needs `{missing[0]}`" if missing else None


def attributes(tree) -> list:
    """`self.x` in a class without a base, when nothing in the file gives an object an `x`."""
    out = []
    asked = {n.args[1].value for n in trees.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hasattr" and len(
        n.args) > 1 and isinstance(n.args[1], ast.Constant)}
    below = {b.id for c in trees.walk(tree) if isinstance(c, ast.ClassDef) for b in c.bases if isinstance(b, ast.Name)}
    added = {id(n.target) for n in trees.walk(tree) if isinstance(n, ast.AugAssign)}        # `self.n += 1` needs one
    stored = {n.attr for n in trees.walk(tree) if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load) and id(n) not in added}
    if any(isinstance(n, ast.Name) and n.id in ("setattr", "getattr") or
           isinstance(n, ast.FunctionDef) and n.name in ("__getattr__", "__getattribute__") for n in trees.walk(tree)):
        return out
    made = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - {
        b.id for c in trees.walk(tree) if isinstance(c, ast.ClassDef) for b in c.bases if isinstance(b, ast.Name)}
    for c in (n for n in trees.walk(tree) if isinstance(n, ast.ClassDef) and not n.bases and not n.keywords):
        if c.name not in made or not any(isinstance(a, ast.arg) and a.arg == "self" for a in trees.walk(c)):           # (a part of other classes, which have the rest)
            continue
        if any(trees.text(d.func if isinstance(d, ast.Call) else d).split(".")[-1] not in ("dataclass", "total_ordering") for d in c.decorator_list):
            continue
        where = tree if c.name in below else c          # (another class may have what its base reads)
        own = stored | asked | {m.name for m in trees.walk(where) if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))} | {
            x.id for x in trees.walk(where) if isinstance(x, ast.Name) and not isinstance(x.ctx, ast.Load)} | {
            (a.asname or a.name).split(".")[0] for x in c.body if isinstance(x, (ast.Import, ast.ImportFrom)) for a in x.names}
        for s in c.body:
            if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "__slots__":
                own |= {x.value for x in trees.walk(s.value) if isinstance(x, ast.Constant)}
        for n in trees.walk(c):
            if isinstance(n, ast.Attribute) and (isinstance(n.ctx, ast.Load) or id(n) in added) and isinstance(n.value, ast.Name) \
                    and n.value.id == "self" and n.attr not in own and not n.attr.startswith("__"):
                out.append(Diag("E0101", f"class `{c.name}` has no `{n.attr}`", n.lineno, n.col_offset + 1,
                                fix=suggest(n.attr, own)))
    return out
