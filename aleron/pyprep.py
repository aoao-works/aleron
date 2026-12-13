"""The last resort of `aleron from-python`: data preparation that Aleron cannot express runs as Python.

Reading text, building a vocabulary from word counts, turning words into ids: Python's strings, lists and
dicts have no Aleron counterpart. When the translation stops (X0001) inside the statements that come before
the model (no nn.Module, optimizer or backward in them), those statements move into a function `prep()` of
a Python file next to the .ale, declared with `extern`, which Aleron calls; everything from the model on is
translated and checked as usual. This is how a Aleron programmer writes such a program by hand
(bench/reference/aleron/reviews).

The types of the values prep() hands over are read by running those statements once, with the data files,
when translating: as the column count of a CSV file is read from the file. Row counts stay `?`; an Int the
rest of the program only reads (a vocabulary size, `len(vocab) + 2`) becomes a number of the translation, so
it can size a model, like a column count does.
"""
from __future__ import annotations

import ast
import builtins
import copy
import json
import os
import re
import subprocess
import sys
import tempfile

from . import trees

_MODEL_ATTRS = ("backward", "parameters", "state_dict", "load_state_dict", "zero_grad")
_TORCH_DT = {"float32": "f32", "float64": "f64", "int64": "i64", "int32": "i32", "bool": "bool"}


def _dotted(e) -> str | None:
    if isinstance(e, ast.Name):
        return e.id
    if isinstance(e, ast.Attribute):
        d = _dotted(e.value)
        return d and d + "." + e.attr
    return None


def _is_seed(st) -> bool:
    return isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and (
        _dotted(st.value.func) or "").split(".")[-1] in ("manual_seed", "seed")


def _const_assign(st) -> bool:
    return isinstance(st, ast.Assign) and all(isinstance(t, (ast.Name, ast.Tuple)) for t in st.targets) and all(
        isinstance(n, (ast.Constant, ast.Tuple, ast.UnaryOp, ast.BinOp, ast.operator, ast.unaryop, ast.Load))
        for n in trees.walk(st.value))


def _guard(st) -> bool:
    return isinstance(st, ast.If) and _dotted(getattr(st.test, "left", None)) == "__name__"


def _script(tree: ast.Module):
    """-> (the list holding the program's statements, those statements, main() or None)."""
    main = next((f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "main"), None)
    if main is not None:
        return main.body, list(main.body), main
    stmts = [st for st in tree.body if not isinstance(st, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
             and not _guard(st) and not _const_assign(st)
             and not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))]
    return tree.body, stmts, None


def _calls(node) -> set:
    return {n.func.id for n in trees.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def _modelish(tree: ast.Module):
    """-> a test: does this statement build, train, save or load a model (itself or through a function)?"""
    classes = {c.name for c in tree.body if isinstance(c, ast.ClassDef)}
    fns = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}

    def direct(node) -> bool:
        for n in trees.walk(node):
            if isinstance(n, ast.Name) and (n.id in classes or n.id in ("nn", "optim")):
                return True
            if isinstance(n, ast.Attribute) and n.attr in _MODEL_ATTRS:
                return True
            d = _dotted(n) if isinstance(n, ast.Attribute) else None
            if d and (d.startswith(("torch.nn", "torch.optim")) or d in ("torch.save", "torch.load")):
                return True
        return False
    model_fns = {k for k, f in fns.items() if direct(f)}
    changed = True
    while changed:
        changed = False
        for k, f in fns.items():
            if k not in model_fns and _calls(f) & model_fns:
                model_fns.add(k)
                changed = True
    return lambda st: direct(st) or bool(_calls(st) & model_fns)


_TEXT_METHODS = ("lower", "upper", "casefold", "isalpha", "isalnum", "translate", "join", "startswith", "endswith")


def _textual(nodes) -> bool:
    """Text and vocabulary work Aleron has no values for: lower-casing and other word methods, splitting into
    words (split() / split(" ")), a vocabulary (Counter, dict.get(w, unk)). Reading numbers out of CSV lines
    (strip().split(",")) is not: Aleron reads those itself and checks what is done with them."""
    for st in nodes:
        for n in trees.walk(st):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr in _TEXT_METHODS:
                return True
            if isinstance(f, ast.Attribute) and f.attr == "split" and (not n.args or isinstance(n.args[0], ast.Constant)
                                                                        and n.args[0].value == " "):
                return True
            if isinstance(f, ast.Attribute) and f.attr == "get" and len(n.args) == 2:
                return True
            if (_dotted(f) or "").split(".")[-1] in ("Counter", "defaultdict"):
                return True
    return False


def _first_sets(name: str, stmts) -> bool:
    """The first of `stmts` that mentions `name` sets it before reading it (`for i in ...`, `i = 0`)."""
    for st in stmts:
        if not any(isinstance(n, ast.Name) and n.id == name for n in trees.walk(st)):
            continue
        if isinstance(st, ast.For):
            return any(isinstance(n, ast.Name) and n.id == name for n in trees.walk(st.target)) and not any(
                isinstance(n, ast.Name) and n.id == name for n in trees.walk(st.iter))
        if isinstance(st, ast.Assign):
            return any(isinstance(n, ast.Name) and n.id == name for t in st.targets for n in trees.walk(t)) and not any(
                isinstance(n, ast.Name) and n.id == name for n in trees.walk(st.value))
        return False
    return False


def _stored(stmts) -> list:
    out = []
    for st in stmts:
        comp = {n.id for c in trees.walk(st) if isinstance(c, ast.comprehension) for n in trees.walk(c.target)
                if isinstance(n, ast.Name)}
        for n in trees.walk(st):
            if isinstance(n, ast.Name) and n.id in comp:
                continue
            name = None
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                name = n.id
            elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                name = n.name
            if name and name not in out:
                out.append(name)
    return out


def _loaded(nodes) -> set:
    return {n.id for st in nodes for n in trees.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _only_len(name: str, nodes) -> bool:
    """Every read of `name` is len(name)."""
    reads = [n for st in nodes for n in trees.walk(st) if isinstance(n, ast.Name) and n.id == name
             and isinstance(n.ctx, ast.Load)]
    lens = [n for st in nodes for n in trees.walk(st) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "len" and len(n.args) == 1 and isinstance(n.args[0], ast.Name) and n.args[0].id == name]
    return bool(reads) and len(reads) == len(lens)


# a part of the program runs while it is checked: behind the fence of guard.py, like all of it later
_FENCED = '''
import sys
sys.path.append(sys.argv[2])
from aleron import guard, local
local.install({}, ".")
guard.keep_env()
guard.install([__file__], writes=[sys.argv[1]])
'''
_PROBE = '''
import json as __json, sys as __sys
__rec = []
def __kind(v):
    torch, np = __sys.modules.get("torch"), __sys.modules.get("numpy")   # only what the program imported
    if torch is not None and isinstance(v, torch.Tensor):
        return ["T", str(v.dtype).replace("torch.", ""), list(v.shape)]
    if np is not None and isinstance(v, np.ndarray):
        return ["A", str(v.dtype), list(v.shape)]
    if isinstance(v, bool) or np is not None and isinstance(v, np.bool_):
        return ["Bool"]
    if isinstance(v, int) or np is not None and isinstance(v, np.integer):
        return ["Int", int(v)]
    if isinstance(v, float) or np is not None and isinstance(v, np.floating):
        return ["Float"]
    if isinstance(v, str):
        return ["Str"]
    if isinstance(v, (list, tuple, dict, set)):
        return ["Len", len(v)]
    return ["?"]
def __snap(g, names):
    __rec.append({n: __kind(g[n]) for n in names if n in g})
    with open(__sys.argv[1], "w") as f:
        __json.dump(__rec, f)
'''


def _defines(st) -> set:
    if isinstance(st, ast.Import):
        return {(a.asname or a.name).split(".")[0] for a in st.names}
    if isinstance(st, ast.ImportFrom):
        return {a.asname or a.name for a in st.names}
    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {st.name}
    return {n.id for n in trees.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _uses(st) -> set:
    return {n.id for n in trees.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _header(tree: ast.Module, script: list, region: list) -> list:
    """The part of the program's top level (imports, constants, set-up lines, functions, classes) that the
    region's statements use, directly or through what they use: the probe does not import torch or define
    the model when the data preparation needs neither (most of a check's time was that import)."""
    body = [st for st in tree.body if not any(st is x for x in script) and not _guard(st)
            and not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and _dotted(st.value.func) == "main")]
    need = set().union(*[_uses(st) for st in region]) if region else set()
    keep = set()
    changed = True
    while changed:
        changed = False
        for i, st in enumerate(body):
            if i not in keep and _defines(st) & need:
                keep.add(i)
                need |= _uses(st)
                changed = True
    have = set().union(*[_defines(body[i]) for i in keep]) if keep else set()
    for i, st in enumerate(body):    # set-up lines (np.random.seed(0)) that use only what is kept
        if i not in keep and not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                                 ast.Import, ast.ImportFrom)) and _uses(st) <= have | _BUILTINS:
            keep.add(i)
    return [ast.unparse(st) for i, st in enumerate(body) if i in keep]


_BUILTINS = set(dir(builtins))


def _data_dir(path: str, stmts) -> str:
    here = os.path.dirname(os.path.abspath(path))
    names = [n.value for st in stmts for n in trees.walk(st) if isinstance(n, ast.Constant)
             and isinstance(n.value, str) and "." in n.value and len(n.value) < 80]
    if names and any(os.path.exists(os.path.join(here, x)) for x in names):
        return here
    cwd = os.getcwd()
    if not names or any(os.path.exists(os.path.join(cwd, x)) for x in names):
        return cwd
    best, most = cwd, 0      # checking from elsewhere: a folder below holding the files (bench/data/reviews)
    for root, dirs, files in os.walk(cwd):
        dirs[:] = [d for d in dirs if not d.startswith((".", "_")) and d != "node_modules"
                   and root.count(os.sep) - cwd.count(os.sep) < 3]
        k = sum(x in files for x in names)
        if k > most:
            best, most = root, k
    return best


def _aleron_type(k, rows: dict | None) -> str | None:
    if k[0] in ("T", "A"):
        dt = _TORCH_DT.get(k[1])
        if k[0] == "A" and dt in ("f64", "i32"):
            dt = {"f64": "f32", "i32": "i64"}[dt]     # numpy data: as np.loadtxt's numbers are in Aleron
        if dt is None or not k[2]:
            return None
        if rows is None:     # not rows of a data file (torch.randn(...), a column mean): its sizes are fixed
            return f"Tensor[{dt}, {', '.join(str(d) for d in k[2])}]"
        r = rows.setdefault(k[2][0], f"?N{len(rows) + 1}")
        return f"Tensor[{dt}, {', '.join([r] + [str(d) for d in k[2][1:]])}]"
    return {"Int": "Int", "Float": "Float", "Bool": "Bool", "Str": "Str"}.get(k[0])


_ENV_KEEP = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "TMPDIR", "PATHEXT", "COMSPEC",
             "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL", "VIRTUAL_ENV")


def _probe(text: str, data: str):
    """Run the probe in the data folder and return its snapshots. The probe sees no environment variables
    beyond what Python needs (no API keys or tokens), no stdin, and runs only after the safety checks
    passed. Its result is kept (keyed by the probe's text and the size and time of the data folder's files):
    an agent re-checks the same data preparation many times while it fixes the model or the training."""
    import hashlib
    h = hashlib.sha256(text.encode("utf-8"))
    try:
        for e in sorted(os.scandir(data), key=lambda e: e.name):
            if e.is_file() and not e.name.endswith((".py", ".ale", ".pyc")):
                st = e.stat()
                h.update(f"{e.name}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    except OSError:
        pass
    h.update(sys.executable.encode())
    cache = os.path.join(tempfile.gettempdir(), "aleron_probe_cache")
    hit = os.path.join(cache, h.hexdigest() + ".json")
    try:
        with open(hit, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        pass
    env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="aleron_prep_") as tmp:
        probe_py = os.path.join(tmp, "probe.py")
        rec = os.path.join(tmp, "rec.json")
        with open(probe_py, "w", encoding="utf-8") as f:
            f.write(_FENCED + text)
        try:
            subprocess.run([sys.executable, probe_py, rec, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))], cwd=data, capture_output=True, env=env,
                           timeout=300, stdin=subprocess.DEVNULL)
            with open(rec, encoding="utf-8") as f:
                snaps = json.load(f)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
    try:
        os.makedirs(cache, exist_ok=True)
        with open(hit + ".tmp", "w", encoding="utf-8") as f:
            json.dump(snaps, f)
        os.replace(hit + ".tmp", hit)
    except OSError:
        pass
    return snaps


def plan(src: str, path: str, line: int):
    """A plan to run the statements before the model as Python, when the translation stopped at `line` inside
    them; None when it does not apply."""
    tree = ast.parse(src, path)
    owner, stmts, main = _script(tree)
    modelish = _modelish(tree)
    limit = next((i for i, st in enumerate(stmts) if modelish(st)), None)
    if limit is None:
        return None          # no model: nothing would be left for Aleron to check
    fns = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    j = next((i for i, st in enumerate(stmts[:limit]) if st.lineno <= line <= st.end_lineno), None)
    later = next((st for st in stmts[limit:] if st.lineno <= line <= st.end_lineno), None)
    if j is None and later is None:
        # a model class reads a global the data sets (nn.Embedding(vocab_size, 32) in __init__)
        later = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.lineno <= line <= c.end_lineno),
                     None)
    if j is None and later is not None:
        # the model statement stops on a value of the statements before it (Bag(len(vocab) + 2)): they run
        # as Python up to the last one that sets it
        reads = {n.id for n in trees.walk(later) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        j = max((i for i, st in enumerate(stmts[:limit]) if set(_stored([st])) & reads), default=None)
        if j is None:
            return None
    if j is None:
        f = next((f for f in fns.values() if f is not main and f.lineno <= line <= f.end_lineno), None)
        if f is None:
            return None
        users = {f.name}
        changed = True
        while changed:
            changed = False
            for k, g in fns.items():
                if k not in users and _calls(g) & users:
                    users.add(k)
                    changed = True
        j = next((i for i, st in enumerate(stmts[:limit]) if _calls(st) & users), None)
        if j is None:
            return None
    taken = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name)} | set(fns)
    fn = "prep"
    while fn in taken:
        fn += "_data"
    cands = _stored(stmts[:limit])
    if not cands:
        return None
    script = [] if main is not None else stmts
    probe = [_PROBE] + _header(tree, script, stmts[:limit])
    lines = []
    for st in stmts[:limit]:
        lines.append(ast.unparse(st))
        lines.append(f"__snap({'locals()' if main is not None else 'globals()'}, {cands!r})")
    if main is not None:
        probe.append("def __run():\n" + "\n".join("    " + x for b in lines for x in b.split("\n")) + "\n__run()")
    else:
        probe += lines
    data = _data_dir(path, stmts[:limit])
    snaps = _probe("\n".join(probe) + "\n", data)
    if snaps is None:
        return None
    defs = {f.name: f for f in tree.body if isinstance(f, (ast.FunctionDef, ast.ClassDef)) and f is not main}
    for k in range(j + 1, min(limit, len(snaps)) + 1):
        region, rest = stmts[:k], stmts[k:]
        reach, todo = set(), list(_loaded(rest) | set().union(*[_calls(st) for st in rest] or [set()]))
        while todo:          # the functions and classes the rest uses (they may read globals of the region)
            n = todo.pop()
            if n in defs and n not in reach:
                reach.add(n)
                todo += list(_loaded([defs[n]]) | _calls(defs[n]))
        seen = rest + ([] if main is not None else [defs[n] for n in reach])
        free = set()         # names the functions the rest uses read as globals
        for n in ([] if main is not None else reach):
            d = defs[n]
            own = {a.arg for a in trees.walk(d) if isinstance(a, ast.arg)} | set(_stored(d.body))
            free |= _loaded([d]) - own
        live = [n for n in _stored(region) if n in free or n in _loaded(rest) and not _first_sets(n, rest)]
        snap = snaps[k - 1]
        ret, consts, kinds, ok = [], {}, {}, True
        later = set(_stored(rest))
        for n in live:
            kd = snap.get(n, ["?"])
            if kd[0] == "Len" and _only_len(n, seen) and n not in later:
                consts[f"len({n})"] = kd[1]
                continue
            if kd[0] == "Int" and n not in later:
                consts[n] = kd[1]
                continue
            if _aleron_type(kd, {}) is None or kd[0] in ("T", "A") and kd[1] == "bool":
                ok = False         # (a row mask: the rows it picks are taken in Python too)
                break
            ret.append((n, kd))
            kinds[n] = kd[0]
        if not ok:
            continue
        used, todo = [], [n for st in region for n in _calls(st)]
        while todo:
            n = todo.pop()
            if n in defs and defs[n] not in used:
                used.append(defs[n])
                todo += list(_calls(defs[n]))
        files = {n.value for st in region + used for n in trees.walk(st) if isinstance(n, ast.Constant)
                 and isinstance(n.value, str) and 0 < len(n.value) < 200 and os.path.isfile(os.path.join(data, n.value))}
        deps, mixed = _deps(region, defs, files)
        counts = {}
        for f in files:
            with open(os.path.join(data, f), encoding="utf-8", errors="replace") as fh:
                counts[f] = sum(1 for line in fh if line.strip())
        for n, kd in ret:      # a value of a mixed statement: the files with its row count (with or without header)
            if deps is None or not (n in mixed or any(_TEST.search(f) for f in deps.get(n, ())) and any(
                    not _TEST.search(f) for f in deps.get(n, ()))):
                continue
            d = deps.get(n, set())
            keep = {f for f in d if kd[0] in ("T", "A") and kd[2] and kd[2][0] in (counts[f], counts[f] - 1)}
            if any(_TEST.search(f) for f in keep) and any(not _TEST.search(f) for f in keep):
                deps = None      # a test file and another of the same size: unclear, only text work moves to Python
            elif keep:
                deps[n] = keep   # the rows of that file (xt = encode(test, vocab): test.tsv)
            # no file has its row count (np.vstack([tr, te])): it keeps every file it was computed from
        if deps is None and not _textual(region + used):
            return None      # numbers only, and where they come from is unclear: the translation keeps stopping
        groups, gfiles = {}, {}
        for n, kd in ret:      # one function per row count and test-or-not: X_test and y_test keep one size
            d = deps.get(n, set()) if deps is not None else set()
            rows_of = kd[2][0] if kd[0] in ("T", "A") and kd[2] else None
            g = (rows_of, any(_TEST.search(f) for f in d)) if deps is not None else ()
            groups.setdefault(g, []).append((n, kd))
            gfiles[g] = gfiles.get(g, set()) | d
        out, taken2, seen_rows = [], set(taken), 0
        for g, items in groups.items():
            key = sorted(gfiles[g])
            name = fn if not out else f"{fn}_{len(out) + 1}"
            while name in taken2:
                name += "_"
            taken2.add(name)
            rows = {}         # ?N1, ?N2, ...: a size shared within one function, numbered across all of them
            types = [_aleron_type(kd, rows if deps is None or any(
                kd[2] and kd[2][0] in (counts[f], counts[f] - 1) for f in deps.get(n, ())) else None) for n, kd in items]
            types = [re.sub(r"\?N(\d+)", lambda m: f"?N{int(m.group(1)) + seen_rows}", t) for t in types]
            seen_rows += len(rows)
            out.append({"fn": name, "files": list(key), "names": [n for n, _ in items], "types": types})
        return {"lines": [(st.lineno, st.col_offset) for st in region if not _is_seed(st)],
                "groups": out, "consts": consts, "kinds": kinds,
                "module": _module(tree, region, out, main, script, path),
                "file": os.path.splitext(os.path.basename(path))[0] + "_prep.py",
                "last": region[-1].end_lineno, "tagged": deps is not None}
    return None


_TEST = re.compile(r"(?i)(^|[^a-z])(test|holdout)([^a-z]|$)")
_MUTATE = ("append", "extend", "update", "add", "insert", "setdefault")


def _per_file(region: list, files: set) -> list:
    """The region with each loop over a list of data files (for name in ["unlabeled.csv", "test.csv"]: ...)
    written out once per file, `if name == "unlabeled.csv":` decided and a try's body kept: what each file's
    pass computes then depends on that file only (for _deps; the region itself runs as written)."""
    lists: dict = {}
    out: list = []

    def strs(e):
        if isinstance(e, ast.Name) and e.id in lists:
            return lists[e.id]
        if isinstance(e, (ast.List, ast.Tuple)) and e.elts and all(
                isinstance(x, ast.Constant) and isinstance(x.value, str) for x in e.elts):
            vals = [x.value for x in e.elts]
            return vals if any(v in files for v in vals) else None
        return None

    def decide(test, var, val):
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
            l, r = test.left, test.comparators[0]
            if isinstance(r, ast.Name) and r.id == var:
                l, r = r, l
            if isinstance(l, ast.Name) and l.id == var and isinstance(r, ast.Constant):
                return (r.value == val) == isinstance(test.ops[0], ast.Eq)
        return None

    def expand(stmts, var, val):
        res = []
        for st in stmts:
            if isinstance(st, ast.If):
                d = decide(st.test, var, val)
                if d is not None:
                    res += expand(st.body if d else st.orelse, var, val)
                    continue
            if isinstance(st, ast.Try):
                res += expand(st.body, var, val)
                continue
            res.append(_Subst(var, val).visit(copy.deepcopy(st)))
        return res

    for st in region:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) \
                and strs(st.value) is not None:
            lists[st.targets[0].id] = strs(st.value)
        vals = strs(st.iter) if isinstance(st, ast.For) and isinstance(st.target, ast.Name) and not st.orelse else None
        if vals is None:
            out.append(st)
            continue
        for v in vals:
            out += expand(st.body, st.target.id, v)
    return out


class _Subst(ast.NodeTransformer):
    def __init__(self, name: str, value: str):
        self.name, self.value = name, value

    def visit_Name(self, n):
        if n.id == self.name and isinstance(n.ctx, ast.Load):
            return ast.copy_location(ast.Constant(self.value), n)
        return n


def _deps(region: list, defs: dict, files: set):
    """-> (name -> the data files its value is computed from, so Aleron knows test data from the rest; the names
    set by a statement that mixes test and other files in more than one name)."""
    def consts(node, seen=()):
        out = {n.value for n in trees.walk(node) if isinstance(n, ast.Constant) and n.value in files}
        for c in _calls(node):
            if c in defs and c not in seen:
                out |= consts(defs[c], seen + (c,))
        return out
    env: dict = {}
    mixed: set = set()
    for st in _per_file(region, files):
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Tuple) \
                and isinstance(st.value, ast.Tuple) and len(st.targets[0].elts) == len(st.value.elts):
            pairs = list(zip(st.targets[0].elts, st.value.elts))     # a, b = f(x), g(y)
        else:
            pairs = [(None, st)]
        for tgt, val in pairs:
            node = val if tgt is not None else st
            direct = consts(node)
            keyed = {id(n.value) for n in trees.walk(node) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                     and isinstance(n.slice, ast.Constant) and n.slice.value in files}   # data["unlabeled.csv"]: that file
            reads = {n.id for n in trees.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                     and id(n) not in keyed}
            d = direct | set().union(*[env.get(n, set()) for n in reads])
            if tgt is not None:
                touched, plain = set(_stored([tgt])), True
            else:
                touched = set(_stored([st]))
                for n in trees.walk(st):        # counts[w] = ..., xs.append(...): the container changes
                    if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
                        touched.add(n.value.id)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATE \
                            and isinstance(n.func.value, ast.Name):
                        touched.add(n.func.value.id)
                plain = isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
            if len(touched) > 1 and any(_TEST.search(f) for f in d) and any(not _TEST.search(f) for f in d):
                mixed |= touched     # (xtr, ytr), (xte, yte) = (f(d) for d in (tr, te)): which is which comes later
            for n in touched:
                env[n] = set(d) if plain else env.get(n, set()) | d
    return env, mixed


def _module(tree: ast.Module, region: list, groups: list, main, script: list, path: str) -> str:
    names = [n for g in groups for n in g["names"]]
    body = [ast.unparse(st) for st in region if not _is_seed(st)]
    ind = "\n".join("        " + line for b in body for line in b.split("\n"))
    g = _stored(region)
    glob = f"    global _done, {', '.join(g)}\n" if main is None and g else "    global _done\n"
    fns = []
    for grp in groups:      # one function per group of values read from the same files (the files are arguments)
        params = ", ".join(f"f{i}" for i in range(len(grp["files"])))
        idx = [names.index(n) for n in grp["names"]]
        got = f"v[{idx[0]}]" if len(idx) == 1 else "(" + ", ".join(f"v[{i}]" for i in idx) + ")"
        fns.append(f"def {grp['fn']}({params}):\n    v = _prep()\n    return {got}\n")
    return (f"# Written by `aleron from-python` from {os.path.basename(path)}: the statements before the model,\n"
            "# which use Python values Aleron does not have (strings, lists, dicts), run here once; Aleron calls\n"
            "# the functions below with the data files each value comes from.\n"
            + "\n".join(_header(tree, script, region)) +"\n\n_done = None\n\n\ndef _prep():\n" + glob
            + "    if _done is None:\n" + (ind or "        pass") + "\n"
            + f"        _done = ({', '.join(names)}{',' if len(names) == 1 else ''})\n    return _done\n\n\n"
            + "\n\n".join(fns))


class _Consts(ast.NodeTransformer):
    def __init__(self, consts: dict):
        self.consts = consts

    def visit_FunctionDef(self, n):
        own = {a.arg for a in trees.walk(n.args) if isinstance(a, ast.arg)} | set(_stored(n.body))
        if own & {k for k in self.consts if not k.startswith("len(")}:    # its own `n`: not the program's value
            return n
        return self.generic_visit(n)

    def visit_Call(self, n):
        if isinstance(n.func, ast.Name) and n.func.id == "len" and len(n.args) == 1 and isinstance(n.args[0], ast.Name) \
                and f"len({n.args[0].id})" in self.consts:
            return ast.copy_location(ast.Constant(self.consts[f"len({n.args[0].id})"]), n)
        return self.generic_visit(n)

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Load) and n.id in self.consts:
            return ast.copy_location(ast.Constant(self.consts[n.id]), n)
        return n


def apply(tree: ast.Module, p: dict) -> None:
    """Replace the planned statements with `a, b = prep()`, put in the numbers it reads, and drop the functions
    only they used."""
    owner, stmts, main = _script(tree)
    at = set(map(tuple, p["lines"]))
    region = [st for st in stmts if (st.lineno, st.col_offset) in at]
    if not region:
        return
    first = region[0]
    calls = []
    for g in p["groups"]:
        names = g["names"]
        tgt = ast.Name(names[0], ast.Store()) if len(names) == 1 else \
            ast.Tuple([ast.Name(n, ast.Store()) for n in names], ast.Store())
        args = [ast.Constant(f) for f in g["files"]]
        calls.append(ast.copy_location(ast.Assign([tgt], ast.Call(ast.Name(g["fn"], ast.Load()), args, [])), first))
    out = []
    for st in owner:
        if st is first:
            out += calls
        elif not any(st is r for r in region):
            out.append(st)
    owner[:] = out
    if p["consts"]:
        for st in (owner if main is not None else tree.body):
            _Consts(p["consts"]).visit(st)
    used_by_region = set()
    for st in region:
        used_by_region |= _calls(st) | _loaded([st])
    tops = {d.name: d for d in tree.body if isinstance(d, (ast.FunctionDef, ast.ClassDef))}
    todo = list(used_by_region)
    while todo:              # and what those functions use (read_split -> tokenize)
        n = todo.pop()
        if n in tops:
            for m in _calls(tops[n]) | _loaded([tops[n]]):
                if m not in used_by_region:
                    used_by_region.add(m)
                    todo.append(m)
    while True:
        defs = [d for d in tree.body if isinstance(d, (ast.FunctionDef, ast.ClassDef)) and d.name in used_by_region]
        live = set()
        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
                live |= {n for n in _loaded([st]) | _calls(st) if n != st.name}
            else:
                live |= _loaded([st]) | _calls(st)
        dead = [d for d in defs if d.name not in live and d is not main]
        if not dead:
            break
        tree.body[:] = [st for st in tree.body if not any(st is d for d in dead)]
    ast.fix_missing_locations(tree)
