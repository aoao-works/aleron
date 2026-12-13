"""PyTorch -> Aleron: translate a PyTorch training script into Aleron, so it can be checked before it runs.

The author writes ordinary PyTorch; `aleron from-python f.py` writes f.ale, runs `aleron check` on it and reports
every diagnostic at the line of the .py file. The translator covers the subset of Python that ML scripts use
(modules, tensor ops, the training loop, CSV loading, minibatches) and maps the PyTorch idioms onto Aleron's:

  opt.zero_grad(); loss.backward(); opt.step()  -> step(opt, loss)
  DataLoader(TensorDataset(x, y), batch_size=B, shuffle=True) -> batches((x, y), size=B, seed=...)
  copy.deepcopy(model.state_dict())             -> copy(model)
  np.loadtxt("f.csv", delimiter=",", skiprows=1) -> read_csv("f.csv", cols=K, header=true)?
  B, T, C = x.shape                             -> size(x, 0), size(x, 1), size(x, 2)

Anything outside the subset is reported at its Python line with a rewrite that is inside it (X0001).
Randomness: Aleron needs a seed for every random call; the translator gives each call site its own seed (the
innermost integer loop variable is added inside loops), so the program is reproducible.
"""
from __future__ import annotations

import ast
import copy
import math
import re
from dataclasses import dataclass, field

from . import trees
from .builtins import BUILTINS
from .lexer import KEYWORDS


class Unsupported(Exception):
    def __init__(self, node, msg: str, fix: str | None = None):
        super().__init__(msg)
        self.line = getattr(node, "lineno", 1)
        self.col = getattr(node, "col_offset", 0) + 1
        self.msg, self.fix = msg, fix


LAYERS = {"Linear", "Conv2d", "MaxPool2d", "Embedding", "LayerNorm", "Dropout"}
ACT_MODULES = {"ReLU": "relu", "GELU": "gelu", "Tanh": "tanh", "Sigmoid": "sigmoid", "Flatten": "flatten",
               "Identity": None}
LOSS_MODULES = {"CrossEntropyLoss": "cross_entropy", "MSELoss": "mse"}
ELEMENTWISE = {"relu", "gelu", "tanh", "sigmoid", "exp", "log", "sqrt", "abs", "round"}
REDUCE = {"mean", "sum", "std", "max", "min", "argmax"}
ALTERNATIVES = {
    "arange": "torch.arange(n) or torch.arange(a, b)",
    "where": "arithmetic with a mask: b + (cond).float() * (a - b)",
    "bincount": "count with ((y == k).float().sum()) per class k",
    "max_pool2d": "nn.MaxPool2d(k) as a layer in __init__",
}
NOOP_METHODS = {"clone", "detach", "cpu", "numpy", "contiguous", "cuda", "requires_grad_", "copy", "tolist"}
SKIP_CALLS = {"zero_grad", "train", "eval", "clip_grad_norm_", "clip_grad_value_", "manual_seed", "seed", "set_num_threads", "use_deterministic_algorithms",
              "requires_grad_"}
MODULE_ROOTS = {"torch", "nn", "F", "np", "numpy", "math", "copy", "random", "optim", "functional"}
FLOAT_FNS = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "floor": math.floor, "ceil": math.ceil}


def dotted(e) -> str | None:
    """`torch.nn.functional.relu` -> "torch.nn.functional.relu"; None if not a plain dotted name."""
    parts = []
    while isinstance(e, ast.Attribute):
        parts.append(e.attr)
        e = e.value
    if isinstance(e, ast.Name):
        parts.append(e.id)
        return ".".join(reversed(parts))
    return None


def lib_name(e) -> str | None:
    """The last part of a library function: `torch.relu`, `F.relu`, `nn.functional.relu` -> "relu"."""
    d = dotted(e)
    if d and "." in d and d.split(".")[0] in MODULE_ROOTS:
        return d.split(".")[-1]
    return None


def kw(call: ast.Call, name: str, pos: int | None = None):
    for k in call.keywords:
        if k.arg == name:
            return k.value
    if pos is not None and len(call.args) > pos:
        return call.args[pos]
    return None


def fmt_float(v: float) -> str:
    s = repr(float(v))
    return s if ("." in s or "e" in s or "n" in s) else s + ".0"


@dataclass
class ModelInfo:
    name: str
    node: ast.ClassDef
    env: dict = field(default_factory=dict)      # __init__ parameters and constant attributes -> values
    fields: list = field(default_factory=list)   # (aleron field name, aleron declaration, py line)
    acts: dict = field(default_factory=dict)     # attribute -> activation fn name (None: identity)
    seqs: dict = field(default_factory=dict)     # attribute -> list of ("field", name) / ("fn", name)
    lists: dict = field(default_factory=dict)    # attribute -> [field names] (ModuleList)
    losses: dict = field(default_factory=dict)   # attribute -> loss fn


class Ctx:
    """Per-function translation state."""
    def __init__(self, tr: "Translator", model: ModelInfo | None, fallible: bool):
        self.tr, self.model, self.fallible = tr, model, fallible
        self.names: dict = {}        # python name -> current aleron name
        self.counts: dict = {}       # aleron base name -> times used
        self.vars: set = set()       # python names that need `var`
        self.declared: set = set()
        self.used: set = set()       # aleron names bound in this function
        self.fresh: set = set()      # (python name, line): a `var` rebound after its last change in a block
        self.loads: set = set()      # python names this function reads
        self.argmax_k: set = set()   # aleron names bound to an argmax (accuracy() may absorb them)
        self.ints: set = set()       # python names holding a Python int (Python `/` makes them float)
        self.floats: set = set()     # python names holding a Python float scalar
        self.runlists: set = set()   # lists only appended to and read with sum/len/mean: a running sum and count
        self.histlists: set = set()  # lists of numbers appended to and read by index / len / max: a growing tensor
        self.vlists: set = set()     # other lists built with append and read by index / len / max / for: a Aleron List
        self.histlen: dict = {}      # history -> the range(N) bound when it gets one item per pass of that loop
        self.fname = None            # the top-level function being translated
        self.masks: set = set()      # names holding a row mask (folds != k)
        self.np_names: set = set()   # names holding numpy arrays (np.loadtxt(...), d[:, :8] of one)
        self.vectors: set = set()    # names holding a 1-D tensor of numbers (torch.zeros(40), curve / 5): v[e] is a number
        self.arrays: set = set()     # names holding a torch.arange / np.arange result
        self.grids: dict = {}        # name -> Aleron dims of a np.zeros((2, 40)) / torch.zeros(5): rows or items set one at a time
        self.pending: set = set()    # rows = [] before a csv row-collector `with open(...)` that fills it
        self.model_of: dict = {}     # python name -> the Aleron model type it holds
        self.stepped = False         # an optimizer step used the last loss.backward()
        self.composites: dict = {}   # aleron variable of a composed model -> its type
        self.body: list = []         # the function's python statements
        self.aliases: dict = {}      # python name -> ("loss", fn) / ("act", fn) / ("loader", ...) / ("dataset", ...) / ("lambda", node)
        self.argmax: dict = {}       # python name -> (logits aleron expr) for `pred = logits.argmax(1)`
        self.loss: str | None = None
        self.loops: list = []        # aleron names of enclosing integer loop variables
        self.pre: list = []          # lines to emit before the current statement
        self.copies: set = set()     # names whose `None` start is a copy of the model (best_state = None)


class Translator:
    def __init__(self, src: str, path: str = "<input>", prep: dict | None = None):
        self.src, self.path = src, path
        self.prep = prep             # pyprep.plan(): the statements before the model run as Python (extern)
        self.out: list = []          # (indent, text, py line)
        self.notes: list = []
        self.variants: dict = {}     # specialized function -> its python name
        self.consts: dict = {}       # python name -> (aleron name, value)
        self.const_lists: dict = {}  # python name -> literal list of numbers (only used in for loops)
        self.models: dict = {}       # class name -> ModelInfo
        self.fns: dict = {}          # python fn name -> aleron fn name
        self.fallible: set = set()   # python fn names that return a Result (they read files)
        self.pynames: dict = {}      # aleron name -> python name, where they differ (None: differs by function)
        self.synth: dict = {}
        self.fn_vec: set = set()     # functions returning a 1-D tensor of numbers (a curve)
        self.fn_hist: dict = {}      # function -> positions of its returned tuple that are history tensors (-1: all of it)
        self.fn_vlist: dict = {}     # function -> positions of its returned tuple that are Aleron Lists (-1: all of it)
        self.seq_parts: dict = {}    # synthesized model type -> its nn.Sequential items: ("field", f) / ("act", fn)        # body of a model made from nn.Sequential(...) -> its name
        self.param_alias: dict = {}  # python fn name -> {param index: (name, criterion/activation constructor)}
        self.free: dict = {}         # python fn name -> script variables it reads (extra parameters)
        self.fn_aliases: dict = {}   # python fn name -> script assignments of criterions/activations/lambdas it uses
        self.site = 0
        self.tmp = 0
        self.parents: dict = {}      # id(node) -> parent node
        self.path_bases: set = set() # module names built from __file__ (dropped from file paths)
        self.extra: list = []        # models made for nn.Sequential / a bare layer used as the model

    # ------------------------------------------------------------------ output
    def emit(self, ind: int, text: str, line: int) -> None:
        self.out.append((ind, text, line))

    def aleron(self) -> tuple[str, list]:
        lines, lmap = [], []
        for ind, text, line in self.out:
            if not text:
                continue
            for t in text.split("\n"):
                lines.append("  " * ind + t)
                lmap.append(line)
        return "\n".join(lines) + "\n", lmap

    # ------------------------------------------------------------------ module
    def run(self) -> None:
        try:
            tree = ast.parse(self.src, self.path)
        except SyntaxError as e:
            raise Unsupported(e, f"Python syntax error: {e.msg}")
        from .pyspec import (assume_files_exist, drop_dead_lists, drop_file_handlers, drop_path_helpers, inline_str_consts,
                             csv_to_loadtxt, drop_none_parts, expand_literal_comps, inline_nested_defs, specialize,
                             unroll_static_appends, split_tuple_vars, inline_callbacks,
                             specialize_flags,
                             split_nested_unpacking, unpack_tuple_indexes, unroll_file_lists,
                             unroll_file_dicts)
        if self.prep is not None:
            from .pyprep import apply
            apply(tree, self.prep)       # words, vocab, ids = ... -> x, y = prep() (Python behind `extern`)
        inline_str_consts(tree)      # TRAIN = "train.csv"
        for f in inline_callbacks(tree):     # train(..., on_epoch=record): a copy of train with record's body
            self.notes.append(f"a function passed to `{f}` is inlined into a copy of `{f}`")
        split_nested_unpacking(tree)       # (xtr, ytr), (xva, yva) = load("train.csv"), load("val.csv")
        for g in inline_nested_defs(tree):     # def split(name): ... inside main
            self.notes.append(f"`{g}` defined inside a function is inlined at each call")
        unroll_static_appends(tree)  # patches = []; for r in (0, 4): ... patches.append(p) -> patches = [p_1, ...]
        expand_literal_comps(tree)   # [p.reshape(-1, 16) for p in patches], patches = [a, b, c, d]
        if csv_to_loadtxt(tree):     # with open(p) as f: rows = [r for r in csv.reader(f)] -> np.loadtxt
            self.notes.append("csv.reader rows of numbers are read as one numeric matrix (np.loadtxt)")
        for h in drop_path_helpers(tree):
            self.notes.append(f"`{h}(name)` only finds a file: Aleron reads `name` from where the program runs")
        if assume_files_exist(tree):
            self.notes.append("os.path.exists(...) is taken as True: Aleron stops with `cannot read <file>` "
                              "itself when a file is missing")
        self.notes += unroll_file_dicts(tree)
        self.notes += unroll_file_lists(tree)     # arrays.append(load(name)) for each file; a, b, c = arrays
        if drop_file_handlers(tree):
            self.notes.append("try/except around a file read: Aleron stops with `error: cannot read <file>: <reason>` "
                              "(exit 1) itself, so the except is not needed")
        drop_dead_lists(tree)
        for x in unpack_tuple_indexes(tree):     # d = load(p); d[0], d[1] -> d_0, d_1 = load(p)
            self.notes.append(f"`{x}[k]` of a tuple: the tuple is taken apart where it is assigned")
        for x in split_tuple_vars(tree):         # best = (acc, lr, e); best[0]; acc, lr, e = best -> best_0, ...
            self.notes.append(f"the tuple `{x}` is kept as one variable per slot ({x}_0, {x}_1, ...)")
        self.variants = specialize(tree)    # f(x, eval_x=None) called both ways -> f and f_2
        self.variants.update(specialize_flags(tree))     # load(name, True) / load(name, False) -> load and load_2
        if self.variants:
            drop_none_parts(tree)        # the copy for unlabeled rows returns (x, None): x
            if csv_to_loadtxt(tree):     # the copies' reader loops, now without `if has_label:`
                self.notes.append("csv.reader rows of numbers are read as one numeric matrix (np.loadtxt)")
        self.tree = tree
        for n in trees.walk(tree):
            for c in ast.iter_child_nodes(n):
                self.parents[id(c)] = n
        body = []
        for st in tree.body:
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue    # docstring
            if isinstance(st, ast.If) and dotted(getattr(st.test, "left", None)) == "__name__":
                continue    # if __name__ == "__main__": main()
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and lib_name(st.value.func) in SKIP_CALLS:
                continue    # torch.manual_seed(0)
            if isinstance(st, ast.Assign) and "__file__" in ast.dump(st.value):
                self.path_bases |= {n.id for n in trees.walk(st.targets[0]) if isinstance(n, ast.Name)}
                continue    # HERE = os.path.dirname(__file__): files are read from the working directory
            body.append(st)
        classes = [st for st in body if isinstance(st, ast.ClassDef)]
        defs = [st for st in body if isinstance(st, ast.FunctionDef)]
        rest = [st for st in body if not isinstance(st, (ast.ClassDef, ast.FunctionDef))]
        script = []
        for st in rest:
            if (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                    and self.const_value(st.value) is not None and st.targets[0].id not in self.assigned_later(rest, st)):
                self.define_const(st.targets[0].id, st.value, st)
            elif (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                  and self.const_list(st.value) and st.targets[0].id not in self.assigned_later(rest, st)):
                self.const_lists[st.targets[0].id] = st.value
            else:
                script.append(st)
        for c in classes:
            self.models[c.name] = ModelInfo(c.name, c)
        for d in defs:
            self.fns[d.name] = self.global_name(d.name, fn=True)
        self.find_fallible(defs, script)
        if self.prep is not None:
            line = self.prep["lines"][0][0]
            self.emit(0, f'extern "{self.prep["file"]}" {{', line)
            for g in self.prep["groups"]:
                fn, ret = g["fn"], g["types"]
                self.fns[fn] = fn
                self.fallible.add(fn)
                rt = ret[0] if len(ret) == 1 else f"({', '.join(ret)})"
                params = ", ".join(f"f{i}: Str" for i in range(len(g["files"])))
                self.emit(1, f"fn {fn}({params}) -> Result[{rt}, Str] uses {{fs}}", line)
            self.emit(0, "}", line)
        self.find_param_alias(defs)
        if not any(d.name == "main" for d in defs):
            self.find_free(defs, script)
        todo = list(classes)
        while todo:
            ready = [c for c in todo if all(o is None or o not in todo for o in self.creators(c))]
            if not ready:
                raise Unsupported(todo[0], "models that contain each other")
            for c in ready:
                self.prepare_model(c, tree)
                todo.remove(c)
        for c in classes:
            self.gen_model(self.models[c.name])
        main = next((d for d in defs if d.name == "main"), None)
        for d in defs:
            if d is not main:
                self.gen_fn(d, None)
        if main is not None:
            script = [st for st in script if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                                                  and dotted(st.value.func) == "main" and not st.value.args)]
            if script:
                st = script[0]
                raise Unsupported(st, "statements at the top level next to `def main()`",
                                  "move them into main() (pass what functions need as parameters)")
            self.gen_fn(main, None, is_main=True)
        elif script:
            self.gen_main(script)
        for ind, text, line in self.extra:
            self.emit(ind, text, line)

    def read_later(self, target, name: str) -> bool:
        """Is the value this unpacking stores in `name` read? In its own function: a read after it and before a
        store that surely runs after it (not inside an if / loop the unpacking is outside of), or any read in a
        loop around it (the next pass may read it). A read in another function counts (a global it may see)."""
        fn = self.enclosing(target, (ast.FunctionDef, ast.Lambda))
        scope = fn or self.tree
        loop = self.enclosing(target, (ast.For, ast.While))
        if loop is not None and any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
                                    for n in trees.walk(loop)):
            return True
        own = self.enclosing(target, ast.stmt) or target
        here = (own.end_lineno, own.end_col_offset)     # after this unpacking statement

        def blocks(n) -> set:      # the if / loop / try statements around n, inside the scope
            out, m = set(), self.parents.get(id(n))
            while m is not None and m is not scope:
                if isinstance(m, (ast.If, ast.For, ast.While, ast.Try)):
                    out.add(id(m))
                m = self.parents.get(id(m))
            return out
        mine = blocks(target)
        same = [n for n in trees.walk(scope) if isinstance(n, ast.Name) and n.id == name
                and self.enclosing(n, (ast.FunctionDef, ast.Lambda)) is fn]
        def local_to(g) -> bool:       # g binds `name` itself (a parameter or an assignment): not our value
            if g is None:
                return False
            return name in {a.arg for a in trees.walk(g) if isinstance(a, ast.arg)} or any(
                isinstance(m, ast.Name) and m.id == name and isinstance(m.ctx, ast.Store) for m in trees.walk(g))
        for n in trees.walk(self.tree):
            if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load):
                g = self.enclosing(n, (ast.FunctionDef, ast.Lambda))
                if g is not fn and not local_to(g):
                    return True
        def stored_at(n):      # x = f(x): the store happens after the whole statement is evaluated
            st = self.enclosing(n, ast.stmt) or n
            return (st.end_lineno, st.end_col_offset) if not isinstance(st, (ast.For, ast.With)) else (n.lineno, n.col_offset)
        reads = [(n.lineno, n.col_offset) for n in same if isinstance(n.ctx, ast.Load)
                 or isinstance(self.enclosing(n, ast.stmt), ast.AugAssign)]       # x += 1 reads x
        stores = sorted(stored_at(n) for n in same if isinstance(n.ctx, ast.Store)
                        and stored_at(n) > here and blocks(n) <= mine)
        end = stores[0] if stores else (10 ** 9, 0)
        return any(here < r < end for r in reads)

    def enclosing(self, node, kinds):
        n = self.parents.get(id(node))
        while n is not None and not isinstance(n, kinds):
            n = self.parents.get(id(n))
        return n

    def creators(self, c: ast.ClassDef) -> list:
        """The classes whose __init__ creates `c` (their sizes decide c's)."""
        out = []
        for n in trees.walk(self.tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == c.name:
                k = self.enclosing(n, ast.ClassDef)
                out.append(k)
        return out

    def assigned_later(self, rest, st) -> set:
        names = set()
        for s in rest:
            if s is st:
                continue
            for n in trees.walk(s):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    names.add(n.id)
        return names

    def global_name(self, name: str, fn=False) -> str:
        if name in KEYWORDS or name in BUILTINS or name in ("main",) and not fn:
            return name + "_"
        return name

    def const_list(self, v) -> bool:
        return isinstance(v, (ast.List, ast.Tuple)) and bool(v.elts) and all(self.const_value(x) is not None for x in v.elts)

    def define_const(self, name: str, value, node) -> None:
        v = self.const_value(value)
        kname = re.sub(r"[^A-Z0-9_]", "_", name.upper())
        if not re.match(r"[A-Z]", kname):
            kname = "C_" + kname
        self.consts[name] = (kname, v)
        self.emit(0, f"const {kname} = {self.lit(v)}", node.lineno)

    def lit(self, v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        return fmt_float(v)

    def const_value(self, e, env: dict | None = None):
        """Evaluate a constant expression (literals, consts, math on them); None if not constant."""
        env = env or {}
        if isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) and not isinstance(e.value, bool):
            return e.value
        if isinstance(e, ast.Name):
            if e.id in env:
                return env[e.id]
            if e.id in self.consts:
                return self.consts[e.id][1]
            return None
        if isinstance(e, ast.Attribute):
            d = dotted(e)
            if d in ("math.pi",):
                return math.pi
            if isinstance(e.value, ast.Name) and e.value.id == "self" and ("self." + e.attr) in env:
                return env["self." + e.attr]
            return None
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
            v = self.const_value(e.operand, env)
            return -v if v is not None else None
        if isinstance(e, ast.BinOp):
            a, b = self.const_value(e.left, env), self.const_value(e.right, env)
            if a is None or b is None:
                return None
            ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                   ast.Div: lambda: a / b, ast.FloorDiv: lambda: a // b, ast.Pow: lambda: a ** b,
                   ast.Mod: lambda: a % b}
            f = ops.get(type(e.op))
            try:
                return f() if f else None
            except (ZeroDivisionError, OverflowError):
                return None
        if isinstance(e, ast.Call):
            n = lib_name(e.func) or (e.func.id if isinstance(e.func, ast.Name) else None)
            args = [self.const_value(a, env) for a in e.args]
            if None in args or e.keywords:
                return None
            if n in FLOAT_FNS and len(args) == 1 and dotted(e.func) and dotted(e.func).startswith(("math.", "np.", "numpy.")):
                return FLOAT_FNS[n](args[0])
            if n == "int" and len(args) == 1 and isinstance(e.func, ast.Name):
                return int(args[0])
            if n == "float" and len(args) == 1 and isinstance(e.func, ast.Name):
                return float(args[0])
        return None

    def find_param_alias(self, defs) -> None:
        """A criterion or activation object passed to a function (train(model, crit)) is used inside it directly."""
        def maker(v):
            if not isinstance(v, ast.Call):
                return False
            last = (dotted(v.func) or "").split(".")[-1]
            if isinstance(v.func, ast.Attribute) and v.func.attr == "manual_seed":
                return maker(v.func.value)        # torch.Generator().manual_seed(0)
            return (last in LOSS_MODULES or last in ACT_MODULES and not v.args
                    or last in ("Generator", "default_rng", "RandomState"))
        made: dict = {}
        sites: dict = {}
        for a in trees.walk(self.tree):
            if isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name) and maker(a.value):
                made.setdefault(a.targets[0].id, []).append(a.value)
            if isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id in self.fns:
                sites.setdefault(a.func.id, []).append(a)
        for d in defs:
            defaults = dict(zip([a.arg for a in d.args.args][len(d.args.args) - len(d.args.defaults):], d.args.defaults))
            for i, p in enumerate(d.args.args):
                vals = []
                if not sites.get(d.name) and maker(defaults.get(p.arg)):
                    vals = [defaults[p.arg]]
                for c in sites.get(d.name, []):
                    arg = c.args[i] if i < len(c.args) else next((k.value for k in c.keywords if k.arg == p.arg), None)
                    if arg is None:
                        arg = defaults.get(p.arg)
                    if maker(arg):
                        vals.append(arg)
                    elif isinstance(arg, ast.Name) and len(made.get(arg.id, [])) == 1:
                        vals.append(made[arg.id][0])
                    else:
                        vals = []
                        break
                if vals and all(ast.dump(v) == ast.dump(vals[0]) for v in vals):
                    self.param_alias.setdefault(d.name, {})[i] = (p.arg, vals[0])

    def find_free(self, defs, script) -> None:
        """Script variables a function reads become extra parameters, passed at every call (Python reads them at call time)."""
        stores, alias = set(), {}
        for st in script:
            for n in trees.walk(st):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    stores.add(n.id)
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                v = st.value
                last = (dotted(v.func) or "").split(".")[-1] if isinstance(v, ast.Call) else ""
                if isinstance(v, ast.Lambda) or last in LOSS_MODULES or last in ACT_MODULES and not v.args:
                    alias[st.targets[0].id] = st
        own, calls = {}, {}
        for d in defs:
            params = {a.arg for a in d.args.args}
            local = {n.id for n in trees.walk(d) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            seen = []
            for n in trees.walk(d):
                if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in stores
                        and n.id not in params and n.id not in local and n.id not in self.consts
                        and n.id not in self.const_lists and n.id not in seen):
                    seen.append(n.id)
            self.fn_aliases[d.name] = [alias[n] for n in seen if n in alias]
            own[d.name] = ([n for n in seen if n not in alias], params | local)
            calls[d.name] = [n.func.id for n in trees.walk(d) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id in self.fns and n.func.id != d.name]
        free = {k: list(v[0]) for k, v in own.items()}
        changed = True
        while changed:
            changed = False
            for k, cs in calls.items():
                for c in cs:
                    for n in free[c]:
                        if n not in free[k] and n not in own[k][1]:
                            free[k].append(n)
                            changed = True
        self.free = free

    def find_fallible(self, defs, script) -> None:
        """Functions that read files (directly or through another function) return a Result in Aleron."""
        reads = {}
        for d in defs:
            calls = set()
            direct = False
            for n in trees.walk(d):
                if isinstance(n, ast.Call):
                    if lib_name(n.func) in ("loadtxt", "genfromtxt") or dotted(n.func) == "open":
                        direct = True
                    elif isinstance(n.func, ast.Name) and n.func.id in self.fns:
                        calls.add(n.func.id)
            reads[d.name] = (direct, calls)
        changed = True
        while changed:
            changed = False
            for name, (direct, calls) in reads.items():
                if name not in self.fallible and (direct or calls & self.fallible):
                    self.fallible.add(name)
                    changed = True

    # ------------------------------------------------------------------ models
    def prepare_model(self, c: ast.ClassDef, tree) -> None:
        m = self.models[c.name]
        bases = [dotted(b) for b in c.bases]
        if not any(b and b.endswith("Module") for b in bases):
            raise Unsupported(c, f"class `{c.name}` is not an nn.Module",
                              "only nn.Module classes translate; use functions and tuples for other data")
        init = next((f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
        params = init.args.args[1:] if init else []
        defaults = init.args.defaults if init else []
        env = {}
        for p, dv in zip(params[len(params) - len(defaults):], defaults):
            v = self.const_value(dv)
            if v is not None:
                env[p.arg] = v
        sites = [n for n in trees.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == c.name]
        seen = set()
        for s in sites:
            vals = dict(env)
            owner = self.enclosing(s, ast.ClassDef)
            oenv = self.models[owner.name].env if owner is not None and owner.name in self.models else {}
            for p, a in zip(params, s.args):
                v = self.const_value(a, oenv)
                if v is None:
                    raise Unsupported(a, f"`{c.name}(...)` is given a size that is not a constant",
                                      f"use a module-level constant (N = 32) or a literal for the sizes of {c.name}")
                vals[p.arg] = v
            for k in s.keywords:
                v = self.const_value(k.value, oenv)
                if v is None:
                    raise Unsupported(k.value, f"`{c.name}({k.arg}=...)` is given a size that is not a constant",
                                      "use a module-level constant or a literal")
                vals[k.arg] = v
            seen.add(tuple(sorted(vals.items())))
        if len(seen) > 1:
            raise Unsupported(sites[-1], f"`{c.name}` is created with different sizes",
                              f"define one class per size (e.g. {c.name}32, {c.name}64) or pass the same values")
        if seen:
            env = dict(next(iter(seen)))
        missing = [p.arg for p in params if p.arg not in env]
        if missing:
            raise Unsupported(init, f"`{c.name}.__init__` parameter `{missing[0]}` has no constant value",
                              "give it a default or create the model with a literal/constant")
        m.env = env
        if init is None:
            return
        for st in init.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                d = dotted(st.value.func) or ""
                if d.endswith("__init__") or "super" in ast.dump(st.value.func):
                    continue
                raise Unsupported(st, "only `self.x = ...` assignments are supported in __init__")
            if isinstance(st, ast.Pass):
                continue
            if not isinstance(st, ast.Assign) or len(st.targets) != 1:
                raise Unsupported(st, "only `self.x = ...` assignments are supported in __init__")
            t, v = st.targets[0], st.value
            if isinstance(t, ast.Tuple):
                vals = self.unpack_values(v, len(t.elts), st)
                for tt, vv in zip(t.elts, vals):
                    self.model_attr(m, tt, vv, st)
            else:
                self.model_attr(m, t, v, st)

    def unpack_values(self, v, n, st):
        if isinstance(v, (ast.Tuple, ast.List)) and len(v.elts) == n:
            return v.elts
        if isinstance(v, ast.GeneratorExp) and len(v.generators) == 1:
            return [v.elt] * n
        raise Unsupported(st, "unpacking that the translator cannot follow", "assign one attribute per line")

    def model_attr(self, m: ModelInfo, t, v, st) -> None:
        if not (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"):
            raise Unsupported(st, "only `self.x = ...` assignments are supported in __init__")
        name = t.attr
        cv = self.const_value(v, m.env)
        if cv is not None:
            m.env["self." + name] = cv
            return
        decl = self.module_decl(m, v, st)
        if decl is None:
            raise Unsupported(v, f"`self.{name}` is not a layer, a model or a constant",
                              "keep only layers (nn.Linear, ...), other nn.Module classes and constants on self")
        kind, val = decl
        if kind == "field":
            m.fields.append((self.field_name(name), val, st.lineno))
        elif kind == "act":
            m.acts[name] = val
        elif kind == "loss":
            m.losses[name] = val
        elif kind == "seq":
            items = []
            for i, (k2, v2) in enumerate(val):
                if k2 == "field":
                    fname = self.field_name(f"{name}_{i}")
                    m.fields.append((fname, v2, st.lineno))
                    items.append(("field", fname))
                elif k2 == "act":
                    items.append(("fn", v2))
                else:
                    raise Unsupported(v, "only layers and activations inside nn.Sequential")
            m.seqs[name] = items
        elif kind == "list":
            names = []
            for i, (k2, v2) in enumerate(val):
                if k2 != "field":
                    raise Unsupported(v, "only layers and models inside nn.ModuleList")
                fname = self.field_name(f"{name}_{i}")
                m.fields.append((fname, v2, st.lineno))
                names.append(fname)
            m.lists[name] = names

    def field_name(self, n: str) -> str:
        return n + "_" if n in KEYWORDS or n in BUILTINS else n

    def module_decl(self, m: ModelInfo, v, st):
        """A module constructor -> ("field", decl) / ("act", fn) / ("loss", fn) / ("seq", [...]) / ("list", [...])."""
        if not isinstance(v, ast.Call):
            if isinstance(v, (ast.List, ast.ListComp)):
                return None
            return None
        d = dotted(v.func) or ""
        last = d.split(".")[-1]
        if isinstance(v.func, ast.Name) and v.func.id in self.models:
            return ("field", v.func.id)
        if last in ACT_MODULES:
            return ("act", ACT_MODULES[last])
        if last in LOSS_MODULES:
            return ("loss", LOSS_MODULES[last])
        if last in ("Sequential", "ModuleList"):
            elts = v.args
            if last == "ModuleList":
                if len(v.args) != 1:
                    raise Unsupported(v, "nn.ModuleList takes one list")
                elts = self.list_items(v.args[0], m.env, st)
            items = []
            for e in elts:
                r = self.module_decl(m, e, st)
                if r is None:
                    raise Unsupported(e, "only layers, activations and models inside nn.Sequential / nn.ModuleList")
                items.append(r)
            return ("seq" if last == "Sequential" else "list", items)
        if last in LAYERS:
            return ("field", self.layer_decl(last, v, m.env))
        return None

    def list_items(self, e, env, st):
        if isinstance(e, ast.List):
            return e.elts
        if isinstance(e, ast.ListComp) and len(e.generators) == 1:
            g = e.generators[0]
            it = g.iter
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and len(it.args) == 1:
                n = self.const_value(it.args[0], env)
                if n is not None:
                    return [e.elt] * int(n)
        raise Unsupported(e, "a list of modules whose length is not known before running",
                          "nn.ModuleList([Block() for _ in range(N)]) with a constant N")

    def layer_decl(self, kind: str, v: ast.Call, env) -> str:
        def c(e):
            if e is None:
                return None
            val = self.const_value(e, env)
            if val is None:
                raise Unsupported(e, f"the size given to nn.{kind} is not a constant",
                                  "use literals or module-level constants for layer sizes")
            if isinstance(e, ast.Name) and e.id in self.consts and not isinstance(val, float):
                return self.consts[e.id][0]
            return self.lit(val)
        if kind == "Linear":
            return f"Linear({c(kw(v, 'in_features', 0))} -> {c(kw(v, 'out_features', 1))})"
        if kind == "Embedding":
            return f"Embedding({c(kw(v, 'num_embeddings', 0))} -> {c(kw(v, 'embedding_dim', 1))})"
        if kind == "LayerNorm":
            return f"LayerNorm({c(kw(v, 'normalized_shape', 0))})"
        if kind == "Dropout":
            return f"Dropout({c(kw(v, 'p', 0)) or '0.5'})"
        if kind == "MaxPool2d":
            return f"MaxPool2d({c(kw(v, 'kernel_size', 0))})"
        if kind == "Conv2d":
            out = f"Conv2d({c(kw(v, 'in_channels', 0))} -> {c(kw(v, 'out_channels', 1))}, k={c(kw(v, 'kernel_size', 2))}"
            s, p = kw(v, "stride", 3), kw(v, "padding", 4)
            if s is not None:
                out += f", stride={c(s)}"
            if p is not None:
                out += f", pad={c(p)}"
            return out + ")"
        raise Unsupported(v, f"nn.{kind} is not supported")

    def gen_model(self, m: ModelInfo) -> None:
        # functional pooling in the methods (F.max_pool2d(x, 2)) becomes a MaxPool2d field
        for n in trees.walk(m.node):
            if isinstance(n, ast.Call) and lib_name(n.func) == "max_pool2d" and len(n.args) >= 2:
                k = self.const_value(n.args[1], m.env)
                if k is not None and f"pool{int(k)}_" not in [f[0] for f in m.fields]:
                    m.fields.append((f"pool{int(k)}_", f"MaxPool2d({int(k)})", n.lineno))
        self.emit(0, f"model {m.name} {{", m.node.lineno)
        for fname, decl, line in m.fields:
            self.emit(1, f"{fname}: {decl}", line)
        outside = {n.func.attr for n in trees.walk(self.tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Attribute)
                   and not (isinstance(n.func.value.value, ast.Name) and n.func.value.value.id == "self")}
        outside |= {n.attr for n in trees.walk(self.tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name) and n.func.value.id != "self" for n in [n.func]}
        methods = {f.name for f in m.node.body if isinstance(f, ast.FunctionDef)}
        for a, items in m.seqs.items():
            if a in outside and a not in methods:     # model.encoder(x) outside the class
                x = "x"
                for kind, n in items:
                    x = f"self.{n}({x})" if kind == "field" else (x if n is None else f"{n}({x})")
                self.emit(1, f"fn {self.field_name(a)}(self, x) {{ {x} }}", m.node.lineno)
        for f in m.node.body:
            if isinstance(f, ast.FunctionDef) and f.name != "__init__":
                if not f.args.args or f.args.args[0].arg != "self":
                    raise Unsupported(f, "a method without `self`", "make it a top-level function")
                self.gen_fn(f, m, ind=1)
        self.emit(0, "}", m.node.lineno)

    # ------------------------------------------------------------------ functions
    def gen_fn(self, f: ast.FunctionDef, model: ModelInfo | None, ind: int = 0, is_main: bool = False) -> None:
        if f.args.vararg or f.args.kwarg or f.args.kwonlyargs:
            raise Unsupported(f, "*args / **kwargs / keyword-only parameters", "use plain parameters")
        fallible = f.name in self.fallible and model is None
        ctx = Ctx(self, model, fallible)
        ctx.fname = f.name if model is None else None
        params = []
        palias = self.param_alias.get(f.name, {}) if model is None else {}
        for i, a in enumerate(f.args.args):
            if i in palias:
                self.assign(ctx, ast.Name(a.arg, ast.Store()), palias[i][1], ind + 1, f.lineno)
                continue
            k = ctx_bind(ctx, a.arg)
            params.append(k)
        if model is None:
            for n in self.free.get(f.name, []):
                params.append(ctx_bind(ctx, n))
            for st in self.fn_aliases.get(f.name, []):
                self.assign(ctx, st.targets[0], st.value, ind + 1, st.lineno)
        name = f.name if model else self.fns.get(f.name, f.name)
        self.emit(ind, f"fn {name}({', '.join(params)}) {{", f.lineno)
        ctx.loads = {n.id for n in trees.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        ctx.body = f.body
        find_vars(ctx, f.body, set(a.arg for a in f.args.args) | set(self.free.get(f.name, []) if model is None else []))
        start = len(self.out)
        self.body(ctx, f.body, ind + 1, top=True, is_main=is_main)
        self.drop_absorbed(ctx, start)
        self.emit(ind, "}", f.lineno)

    def gen_main(self, script) -> None:
        ctx = Ctx(self, None, False)
        self.emit(0, "fn main() {", script[0].lineno)
        ctx.loads = {n.id for st in script for n in trees.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        ctx.body = script
        for d in self.tree.body:      # script names a function reads (its own locals and parameters aside)
            if isinstance(d, ast.FunctionDef):
                own = {n.id for n in trees.walk(d) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                own |= {a.arg for a in d.args.args}
                ctx.loads |= {n.id for n in trees.walk(d) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                              and n.id not in own}
        find_vars(ctx, script, set())
        start = len(self.out)
        self.body(ctx, script, 1, top=True, is_main=True)
        self.drop_absorbed(ctx, start)
        self.emit(0, "}", script[-1].lineno)

    def drop_absorbed(self, ctx: Ctx, start: int) -> None:
        """`pred = logits.argmax(1)` that became part of accuracy(logits, y) and is not used otherwise: drop it."""
        if not ctx.argmax:
            return
        rows = self.out[start:]
        for i, (_, text, _) in enumerate(rows):
            m = re.match(r"(?:let|var) (\w+) = argmax\(", text)
            if not m or m.group(1) not in ctx.argmax_k:
                continue
            k = m.group(1)
            if not any(re.search(rf"\b{k}\b", t) for j, (_, t, _) in enumerate(rows) if j != i):
                self.out[start + i] = (rows[i][0], "", rows[i][2])

    def body(self, ctx: Ctx, stmts, ind: int, top: bool = False, is_main: bool = False) -> None:
        for i, st in enumerate(stmts):
            last = top and i == len(stmts) - 1
            self.stmt(ctx, st, ind, last, is_main)

    def flush(self, ctx: Ctx, ind: int, line: int) -> None:
        for t in ctx.pre:
            self.emit(ind, t, line)
        ctx.pre = []

    def stmt(self, ctx: Ctx, st, ind: int, last: bool, is_main: bool) -> None:
        line = st.lineno
        if isinstance(st, (ast.Pass, ast.Import, ast.ImportFrom, ast.Assert)):
            return
        if isinstance(st, ast.Expr):
            if isinstance(st.value, ast.Constant):
                return
            text = self.expr_stmt(ctx, st.value)
            self.flush(ctx, ind, line)
            if text:
                self.emit(ind, text, line)
            return
        if isinstance(st, ast.Return):
            if ctx.fname and ctx.histlists:
                r = st.value
                pos = ({i for i, x in enumerate(r.elts) if isinstance(x, ast.Name) and x.id in ctx.histlists}
                       if isinstance(r, ast.Tuple) else {-1} if isinstance(r, ast.Name) and r.id in ctx.histlists else set())
                if pos:
                    self.fn_hist[ctx.fname] = pos
            if ctx.fname and ctx.vlists and st.value is not None:
                r = st.value
                pos = ({i for i, x in enumerate(r.elts) if isinstance(x, ast.Name) and x.id in ctx.vlists}
                       if isinstance(r, ast.Tuple) else {-1} if isinstance(r, ast.Name) and r.id in ctx.vlists else set())
                if pos:
                    self.fn_vlist[ctx.fname] = pos
            if st.value is None:
                if not last:
                    self.emit(ind, "return", line)
                return
            if is_main and last and isinstance(st.value, ast.Constant) and st.value.value == 0:
                return      # sys.exit(main()) with a last `return 0`: the exit code of a program that worked
            r = st.value
            if ctx.fname and self.is_vector(ctx, r):
                self.fn_vec.add(ctx.fname)
            if isinstance(r, ast.Name) and r.id in ctx.histlen:
                v = self.hist_value(ctx, r.id)
            elif isinstance(r, ast.Tuple) and any(isinstance(x, ast.Name) and x.id in ctx.histlen for x in r.elts):
                v = "(" + ", ".join(self.hist_value(ctx, x.id) if isinstance(x, ast.Name) and x.id in ctx.histlen
                                    else self.ex(ctx, x) for x in r.elts) + ")"
            else:
                v = self.ex(ctx, st.value)
            self.flush(ctx, ind, line)
            if ctx.fallible:
                v = f"ok({v})"
            self.emit(ind, v if last else f"return {v}", line)
            return
        if isinstance(st, ast.Assign):
            if len(st.targets) != 1:
                raise Unsupported(st, "chained assignment a = b = ...", "one assignment per line")
            return self.assign(ctx, st.targets[0], st.value, ind, line)
        if isinstance(st, ast.AnnAssign):
            if st.value is None:
                return
            return self.assign(ctx, st.target, st.value, ind, line)
        if isinstance(st, ast.AugAssign):
            if isinstance(st.target, ast.Subscript) and isinstance(st.target.value, ast.Name) \
                    and st.target.value.id in ctx.grids:      # curves[li] += np.array(curve)
                load = ast.copy_location(ast.Subscript(st.target.value, st.target.slice, ast.Load()), st)
                v = ast.copy_location(ast.BinOp(left=load, op=st.op, right=st.value), st)
                return self.assign(ctx, st.target, v, ind, line)
            if not isinstance(st.target, ast.Name):
                raise Unsupported(st, "in-place update of an element or attribute", "build a new value instead")
            v = ast.BinOp(left=ast.Name(st.target.id, ast.Load()), op=st.op, right=st.value)
            ast.copy_location(v, st)
            return self.assign(ctx, st.target, v, ind, line)
        if isinstance(st, ast.If):
            return self.if_stmt(ctx, st, ind, is_main)
        if isinstance(st, ast.For):
            return self.for_stmt(ctx, st, ind, is_main)
        if isinstance(st, ast.With) and self.csv_with(ctx, st, ind, line):
            return
        if isinstance(st, ast.With):
            for item in st.items:
                n = lib_name(item.context_expr.func) if isinstance(item.context_expr, ast.Call) else None
                if n not in ("no_grad", "inference_mode", "enable_grad"):
                    ce = item.context_expr
                    if isinstance(ce, ast.Call) and dotted(ce.func) == "open":
                        raise Unsupported(st, "reading a file with open()/csv",
                                          'one line per file: d = np.loadtxt("train.csv", delimiter=",", skiprows=1, '
                                          'dtype=np.float32), then x = torch.tensor(d[:, :K]), y = torch.tensor(d[:, K]).long()')
                    raise Unsupported(st, "`with` other than torch.no_grad()", "drop the with and keep its body")
            return self.body(ctx, st.body, ind, top=last)
        if isinstance(st, ast.Break):
            self.emit(ind, "break", line)
            return
        if isinstance(st, ast.While):
            raise Unsupported(st, "while loops", "use `for i in range(n)` and `break`")
        if isinstance(st, ast.Continue):
            raise Unsupported(st, "continue", "put the rest of the loop body in an `if`")
        if isinstance(st, ast.Try):
            reads = any(isinstance(n, ast.Call) and (lib_name(n.func) in ("loadtxt", "genfromtxt") or dotted(n.func) == "open")
                        for n in trees.walk(st))
            stops = all(h.body and self.stops(h.body[-1]) for h in st.handlers)
            if reads and stops and not st.finalbody and not st.orelse:
                self.notes.append(f"line {line}: try/except around a file read: Aleron stops with "
                                  f"`error: cannot read <file>: <reason>` (exit 1) itself")
                return self.body(ctx, st.body, ind)
            raise Unsupported(st, "try/except", "keep try/except only around a file read (np.loadtxt, open), with "
                              "an except that prints `error: cannot read <file>` and exits (return or sys.exit(1))")
        if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
            raise Unsupported(st, "a nested function or class", "define it at the top level")
        raise Unsupported(st, f"`{type(st).__name__}` statements")

    def csv_with(self, ctx: Ctx, st: ast.With, ind: int, line: int) -> bool:
        """The csv row-collector loop, read as one read_csv and column slices:
            with open(path) as f:
                reader = csv.reader(f); next(reader)
                xs, ys = [], []
                for row in reader:
                    xs.append([float(v) for v in row[:20]]); ys.append(int(row[20]))"""
        if len(st.items) != 1:
            return False
        ce, fv = st.items[0].context_expr, st.items[0].optional_vars
        if not (isinstance(ce, ast.Call) and dotted(ce.func) == "open" and ce.args and isinstance(fv, ast.Name)):
            return False
        reader, header, lists, loop = None, False, [], None
        for b in st.body:
            if (isinstance(b, ast.Assign) and isinstance(b.targets[0], ast.Name) and isinstance(b.value, ast.Call)
                    and (dotted(b.value.func) or "").endswith("reader") and b.value.args
                    and isinstance(b.value.args[0], ast.Name) and b.value.args[0].id == fv.id):
                reader = b.targets[0].id
            elif (isinstance(b, (ast.Expr, ast.Assign)) and isinstance(b.value, ast.Call)
                  and dotted(b.value.func) == "next" and reader is not None):
                header = True
            elif isinstance(b, ast.Assign) and isinstance(b.value, ast.List) and not b.value.elts:
                lists += [t.id for t in b.targets if isinstance(t, ast.Name)]
            elif (isinstance(b, ast.Assign) and isinstance(b.targets[0], ast.Tuple) and isinstance(b.value, ast.Tuple)
                  and all(isinstance(x, ast.List) and not x.elts for x in b.value.elts)):
                lists += [t.id for t in b.targets[0].elts if isinstance(t, ast.Name)]
            elif (isinstance(b, ast.For) and isinstance(b.target, ast.Name) and isinstance(b.iter, ast.Name)
                  and b.iter.id == reader and not b.orelse):
                loop = b
            else:
                return False
        if loop is None:
            return False
        row = loop.target.id

        def col(e):
            v = self.const_value(e, self.env(ctx))
            return int(v) if v is not None else None

        def spec(v, temps):
            """('vec', lo, hi, conv) for a list of a row slice, ('one', k, conv) for one cell."""
            if isinstance(v, ast.Name) and v.id in temps:
                return temps[v.id]
            src, conv = None, None
            if isinstance(v, ast.ListComp) and len(v.generators) == 1 and isinstance(v.elt, ast.Call) \
                    and isinstance(v.elt.func, ast.Name) and v.elt.func.id in ("float", "int") and len(v.elt.args) == 1:
                src, conv = v.generators[0].iter, v.elt.func.id
            if isinstance(v, ast.Call) and dotted(v.func) == "list" and len(v.args) == 1 and isinstance(v.args[0], ast.Call) \
                    and dotted(v.args[0].func) == "map" and len(v.args[0].args) == 2:
                conv, src = dotted(v.args[0].args[0]), v.args[0].args[1]
            if src is not None and conv in ("float", "int"):
                if isinstance(src, ast.Name) and src.id == row:
                    return ("vec", 0, None, conv)
                if isinstance(src, ast.Subscript) and isinstance(src.value, ast.Name) and src.value.id == row \
                        and isinstance(src.slice, ast.Slice) and src.slice.step is None:
                    lo = col(src.slice.lower) if src.slice.lower is not None else 0
                    hi = col(src.slice.upper) if src.slice.upper is not None else None
                    if lo is not None and (src.slice.upper is None or hi is not None):
                        return ("vec", lo, hi, conv)
                return None
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in ("float", "int") \
                    and len(v.args) == 1 and isinstance(v.args[0], ast.Subscript) \
                    and isinstance(v.args[0].value, ast.Name) and v.args[0].value.id == row:
                k = col(v.args[0].slice)
                return ("one", k, v.func.id) if k is not None and k >= 0 else None
            return None

        temps, cols = {}, {}
        for b in loop.body:
            if isinstance(b, ast.If) and isinstance(b.test, ast.UnaryOp) and isinstance(b.test.op, ast.Not) \
                    and isinstance(b.test.operand, ast.Name) and b.test.operand.id == row \
                    and len(b.body) == 1 and isinstance(b.body[0], ast.Continue) and not b.orelse:
                continue          # if not row: continue (blank lines; read_csv skips them too)
            if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name):
                sp = spec(b.value, temps)
                if sp is None:
                    return False
                temps[b.targets[0].id] = sp
                continue
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Call) and isinstance(b.value.func, ast.Attribute) \
                    and b.value.func.attr == "append" and isinstance(b.value.func.value, ast.Name) \
                    and (b.value.func.value.id in lists or b.value.func.value.id in ctx.pending) and len(b.value.args) == 1:
                sp = spec(b.value.args[0], temps)
                if sp is None:
                    return False
                cols[b.value.func.value.id] = sp
                continue
            return False
        if not cols or not set(lists) <= set(cols):
            return False
        # the column count: the file / a `# cols=K` comment, else the largest column the loop reads
        fake = ast.copy_location(ast.Call(ast.Attribute(ast.Name("np", ast.Load()), "loadtxt", ast.Load()),
                                          [ce.args[0]], []), ce)
        used = [sp[2] if sp[0] == "vec" else sp[1] + 1 for sp in cols.values()]
        n_notes = len(self.notes)
        k = self.columns(fake)
        if k is None:
            del self.notes[n_notes:]       # the loop's own columns decide (no run-time count here)
            if any(u is None for u in used):
                raise Unsupported(st, "cannot tell how many columns the CSV file has (it is not next to the .py file)",
                                  "end the `with open(...)` line with a comment giving the count: `# cols=65`")
            k = max(used)
        if not (ctx.fallible or self.is_main_ctx(ctx)):
            raise Unsupported(st, "reading a file inside a model", "read files in main() or a function it calls")
        d = self.fresh(ctx, "csv")
        path = self.ex(ctx, ce.args[0])
        self.flush(ctx, ind, line)
        self.emit(ind, f"let {d} = read_csv({path}, cols={k}, header={'true' if header else 'false'})?", line)
        for name, sp in cols.items():
            if sp[0] == "vec":
                hi = "" if sp[2] is None or sp[2] >= k else str(sp[2])
                lo = "" if sp[1] == 0 else str(sp[1])
                expr = f"{d}[:, {lo}:{hi}]" if (lo or hi) else d
            else:
                expr = f"{d}[:, {sp[1]}]"
            if sp[-1] == "int":
                expr = f"cast({expr}, i64)"
            ctx.aliases[name] = ("rows", expr)
        return True

    def stops(self, st) -> bool:
        if isinstance(st, (ast.Raise, ast.Return)):
            return True
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
            d = dotted(st.value.func) or ""
            return d in ("sys.exit", "exit", "quit", "os._exit")
        return False

    # ---- statements
    def expr_stmt(self, ctx: Ctx, e) -> str | None:
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute):
            meth = e.func.attr
            if meth in SKIP_CALLS:
                return None
            if meth == "backward":
                ctx.stepped = False
                ctx.loss = self.ex(ctx, e.func.value)
                return None
            if meth == "step" and not e.args:
                if ctx.loss is None and ctx.stepped:
                    raise Unsupported(e, "two optimizers stepped after one loss.backward()",
                                      "one optimizer over both models: torch.optim.Adam(list(a.parameters()) + "
                                      "list(b.parameters()), lr=...)")
                if ctx.loss is None:
                    raise Unsupported(e, "opt.step() without loss.backward() before it",
                                      "loss.backward() then opt.step()")
                ctx.stepped = True
                opt = self.ex(ctx, e.func.value)
                loss, ctx.loss = ctx.loss, None
                return f"step({opt}, {loss})"
            if meth == "load_state_dict":
                tgt = e.func.value
                if not isinstance(tgt, ast.Name):
                    raise Unsupported(e, "load_state_dict on something other than a model variable")
                a = e.args[0] if e.args else None
                if isinstance(a, ast.Call) and dotted(a.func) == "torch.load" and a.args \
                        and ctx.model_of.get(tgt.id):         # back.load_state_dict(torch.load("model.pt"))
                    src = f"load_model({ctx.model_of[tgt.id]}, {self.ex(ctx, a.args[0])})?"
                    cur = ctx.names.get(tgt.id)
                    made = re.compile(rf"let {re.escape(cur or '')} = {re.escape(ctx.model_of[tgt.id])}\(seed=\d+\)$")
                    at = next((i for i in range(len(self.out) - 1, -1, -1) if made.match(self.out[i][1])), None)
                    if cur and tgt.id not in ctx.vars and at is not None and not any(
                            re.search(rf"\b{re.escape(cur)}\b", t) for _, t, _ in self.out[at + 1:]):
                        # back = Bag(...) only to load into: the loaded model is `back` itself
                        self.out[at] = (self.out[at][0], f"let {cur} = {src}", self.out[at][2])
                        return None
                    return self.rebind(ctx, tgt.id, src, e)
                src = self.ex(ctx, a)
                return self.rebind(ctx, tgt.id, src, e)
            if meth == "append" and isinstance(e.func.value, ast.Name) and e.func.value.id in ctx.runlists:
                name = e.func.value.id
                v = self.ex(ctx, e.args[0])
                if self.is_int(ctx, e.args[0]):
                    v = f"float({v})"
                total = self.name(ctx, ast.Name(name + "__sum", ast.Load()))
                count = self.name(ctx, ast.Name(name + "__n", ast.Load()))
                return f"{total} = {total} + {v}\n{count} = {count} + 1"
            if meth == "append" and isinstance(e.func.value, ast.Name) and e.func.value.id in ctx.histlists:
                k = self.ex(ctx, e.func.value)
                v = self.ex(ctx, e.args[0])
                return f"{k} = concat([{k}, zeros([1]) + {v}], dim=0)"
            if meth == "append" and isinstance(e.func.value, ast.Name) and e.func.value.id in ctx.vlists:
                k = self.ex(ctx, e.func.value)
                return f"{k} = push({k}, {self.ex(ctx, e.args[0])})"
            if meth in ("append", "extend", "update", "add"):
                raise Unsupported(e, f"`.{meth}` on a list/dict (Aleron has no lists as values)",
                                  "keep running values in variables (var best = ...; if acc > best { ... }) or print as you go")
            if dotted(e.func) in ("torch.save",):
                m = e.args[0]
                if isinstance(m, ast.Call) and isinstance(m.func, ast.Attribute) and m.func.attr == "state_dict":
                    m = m.func.value
                return f"save_model({self.ex(ctx, m)}, {self.ex(ctx, e.args[1])})?"
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "print":
            return self.print_call(ctx, e)
        v = self.ex(ctx, e)
        return v

    def rebind(self, ctx: Ctx, pyname: str, value: str, node) -> str:
        if pyname in ctx.vars:
            return f"{ctx.names[pyname]} = {value}"
        k = ctx_bind(ctx, pyname)
        return f"let {k} = {value}"

    def print_call(self, ctx: Ctx, e: ast.Call) -> str:
        sep = kw(e, "sep")
        if any(k.arg not in ("sep", "flush", "end") for k in e.keywords):
            raise Unsupported(e, "print() keywords other than sep/flush")
        parts = []
        for a in e.args:
            if isinstance(a, ast.JoinedStr):
                parts.append(self.fstring(ctx, a))
            elif isinstance(a, ast.Constant) and isinstance(a.value, str):
                parts.append(self.kstr(a.value))
            else:
                parts.append(self.ex(ctx, a))
        if sep is not None and isinstance(sep, ast.Constant) and sep.value == "" and all(p.startswith('"') for p in parts):
            return "print(" + '"' + "".join(p[1:-1] for p in parts) + '"' + ")"
        return f"print({', '.join(parts)})"

    def kstr(self, s: str) -> str:
        if "{" in s or "}" in s:
            raise Unsupported(None, "a string with { or } (Aleron uses them for interpolation)", "remove the braces")
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'

    def fstring(self, ctx: Ctx, e: ast.JoinedStr) -> str:
        out = []
        for v in e.values:
            if isinstance(v, ast.Constant):
                out.append(self.kstr(v.value)[1:-1])
            else:
                x = self.ex(ctx, v.value)
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", x):
                    t = self.fresh(ctx, "v")
                    ctx.pre.append(f"let {t} = {x}")
                    x = t
                out.append("{" + x + "}")
        return '"' + "".join(out) + '"'

    def row_comp(self, ctx: Ctx, e: ast.ListComp) -> str | None:
        """[r[a:b] for r in X] -> X[:, a:b];  [int(r[k]) for r in X] -> cast(X[:, k], i64);  [float(v) for v in r[a:b]]."""
        if len(e.generators) != 1 or e.generators[0].ifs or not isinstance(e.generators[0].target, ast.Name):
            return None
        r, it, elt = e.generators[0].target.id, e.generators[0].iter, e.elt
        conv = None
        if isinstance(elt, ast.Call) and isinstance(elt.func, ast.Name) and elt.func.id in ("int", "float") and len(elt.args) == 1:
            conv, elt = elt.func.id, elt.args[0]
        if isinstance(elt, ast.ListComp) and conv is None:      # [[float(v) for v in r[:8]] for r in X]
            g = elt.generators[0] if len(elt.generators) == 1 else None
            if g is None or not (isinstance(elt.elt, ast.Call) and isinstance(elt.elt.func, ast.Name)
                                 and elt.elt.func.id in ("int", "float") and len(elt.elt.args) == 1
                                 and isinstance(elt.elt.args[0], ast.Name) and isinstance(g.target, ast.Name)
                                 and elt.elt.args[0].id == g.target.id):
                return None
            conv, elt = elt.elt.func.id, g.iter
        if isinstance(elt, ast.Name) and elt.id == r:
            col = None
        elif isinstance(elt, ast.Subscript) and isinstance(elt.value, ast.Name) and elt.value.id == r:
            col = elt.slice
        else:
            return None
        x = self.atom(ctx, it)
        if col is None:
            out = x
        elif isinstance(col, ast.Slice):
            if col.step is not None:
                return None
            lo = self.index_bound(ctx, col.lower, x, 1) if col.lower is not None else ""
            hi = self.index_bound(ctx, col.upper, x, 1) if col.upper is not None else ""
            out = f"{x}[:, {lo}:{hi}]"
        else:
            out = f"{x}[:, {self.index_bound(ctx, col, x, 1)}]"
        return f"cast({out}, i64)" if conv == "int" else out

    def percent_format(self, e: ast.BinOp) -> ast.JoinedStr:
        """"epoch=%d loss=%.4f" % (e, l) as an f-string (format specs are ignored like in f-strings)."""
        args = list(e.right.elts) if isinstance(e.right, ast.Tuple) else [e.right]
        values, pos = [], 0
        text = e.left.value
        i = 0
        lit = ""
        for m in re.finditer(r"%%|%[-+ #0]*[0-9]*(?:[.][0-9]+)?[diouxXeEfFgGcrs]", text):
            lit += text[i:m.start()]
            i = m.end()
            if m.group() == "%%":
                lit += "%"
                continue
            if pos >= len(args):
                raise Unsupported(e, "a % format with fewer values than placeholders")
            if lit:
                values.append(ast.Constant(lit))
                lit = ""
            values.append(ast.FormattedValue(args[pos], -1, None))
            pos += 1
        lit += text[i:]
        if lit:
            values.append(ast.Constant(lit))
        if pos != len(args):
            raise Unsupported(e, "a % format with more values than placeholders")
        return ast.copy_location(ast.JoinedStr(values), e)

    def fresh(self, ctx: Ctx, base: str) -> str:
        self.tmp += 1
        return f"{base}{self.tmp}_"

    def assign(self, ctx: Ctx, t, v, ind: int, line: int) -> None:
        if self.prep is not None and isinstance(v, ast.Call) and isinstance(v.func, ast.Name) \
                and v.func.id in {g["fn"] for g in self.prep["groups"]}:
            for x in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                k = self.prep["kinds"].get(getattr(x, "id", None))
                {"Int": ctx.ints, "Float": ctx.floats, "A": ctx.np_names}.get(k, set()).add(x.id)
        if isinstance(t, ast.Tuple) and isinstance(v, ast.Call) and isinstance(v.func, ast.Name):
            for i in self.returns_numpy(v.func.id):
                if i < len(t.elts) and isinstance(t.elts[i], ast.Name):
                    ctx.np_names.add(t.elts[i].id)
        if isinstance(t, ast.Tuple) or isinstance(t, ast.List):
            names = []
            for x in t.elts:
                if not isinstance(x, ast.Name):
                    raise Unsupported(t, "unpacking into something other than names")
                names.append(x.id)
            # Python linters accept unused names in an unpacking: they are `_` here
            names = [n if n in ctx.loads and self.read_later(t, n) else "_" for n in names]
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in self.fn_hist:
                ctx.histlists |= {n for i, n in enumerate(names) if i in self.fn_hist[v.func.id] and n != "_"}
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in self.fn_vlist:
                ctx.vlists |= {n for i, n in enumerate(names) if i in self.fn_vlist[v.func.id] and n != "_"}
            # B, T, C = x.shape
            if isinstance(v, ast.Attribute) and v.attr == "shape" or (
                    isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "size" and not v.args):
                obj = self.ex(ctx, v.value if isinstance(v, ast.Attribute) else v.func.value)
                for i, n in enumerate(names):
                    if n != "_":
                        self.emit_assign(ctx, n, f"size({obj}, {i})", ind, line)
                return
            if isinstance(v, (ast.Tuple, ast.List)) and len(v.elts) == len(names):
                elts = [self.placeholder(ctx, n, line, x) if isinstance(x, ast.Constant) and x.value is None else x
                        for n, x in zip(names, v.elts)]
                v = ast.copy_location(ast.Tuple(elts, ast.Load()), v)
                vals = [self.ex(ctx, x) for x in v.elts]
                self.flush(ctx, ind, line)
                for n, x, node in zip(names, vals, v.elts):
                    if n != "_":
                        if self.is_int(ctx, node):
                            ctx.ints.add(n)
                        else:
                            ctx.ints.discard(n)
                        self.emit_assign(ctx, n, x, ind, line, flush=False)
                return
            if isinstance(v, ast.GeneratorExp):
                return self.assign(ctx, t, ast.copy_location(ast.Tuple(self.unpack_values(v, len(names), v), ast.Load()), v), ind, line)
            val = self.ex(ctx, v)
            self.flush(ctx, ind, line)
            if any(n in ctx.vars for n in names):     # best_acc, best_lr = results[0]; then changed in a loop
                tmp = [self.fresh(ctx, "u") if n != "_" else "_" for n in names]
                self.emit(ind, f"let ({', '.join(tmp)}) = {val}", line)
                for n, x in zip(names, tmp):
                    if n != "_":
                        self.emit_assign(ctx, n, x, ind, line, flush=False)
                return
            ks = [ctx_bind(ctx, n) if n != "_" else "_" for n in names]
            self.emit(ind, f"let ({', '.join(ks)}) = {val}", line)
            return
        if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and isinstance(t.slice, ast.Compare)
                and not isinstance(t.slice.ops[0], (ast.In, ast.NotIn, ast.Is, ast.IsNot))):
            # std[std == 0] = 1.0: masked update, written as arithmetic
            x = self.name(ctx, t.value)
            return self.emit_assign(ctx, t.value.id, f"{x} + cast({self.ex(ctx, t.slice)}, f32) * ({self.atom(ctx, v)} - {x})",
                                    ind, line)
        if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in ctx.grids:
            # curves[i] = row / curves[i, j] = v / total[e] = v: the whole array, with that part replaced
            dims = ctx.grids[t.value.id]
            idx = list(t.slice.elts) if isinstance(t.slice, ast.Tuple) else [t.slice]
            if 0 < len(idx) <= len(dims) and not any(isinstance(i, ast.Slice) for i in idx):
                x = self.name(ctx, t.value)
                masks = []
                for k, (i, d) in enumerate(zip(idx, dims)):
                    shape = ", ".join(d if j == k else "1" for j in range(len(dims)))
                    masks.append(f"reshape(cast(arange({d}) == {self.ex(ctx, i)}, f32), [{shape}])")
                part = self.ex(ctx, v)
                if len(idx) < len(dims):      # a row: lined up with the remaining dims
                    rest = ", ".join(["1"] * len(idx) + list(dims[len(idx):]))
                    part = f"reshape({part}, [{rest}])"
                else:
                    part = f"({part})"
                return self.emit_assign(ctx, t.value.id, f"{x} + {' * '.join(masks)} * ({part} - {x})", ind, line)
        if isinstance(t, ast.Attribute) or isinstance(t, ast.Subscript):
            raise Unsupported(t, "assigning to an attribute or an element (Aleron values do not change in place)",
                              "compute a new value: y = torch.cat([...]) / x2 = x * mask, ...")
        name = t.id
        if name in ctx.floats and self.is_int(ctx, v):
            # s = int(round(s)) to print a whole number without ".0": Aleron prints a whole Float that way, so s
            # keeps its type
            v = ast.copy_location(ast.Call(ast.Name("float", ast.Load()), [v], []), v)
        if self.np_total(ctx, v):      # s = X.sum() of a numpy array: a Python number (whole ones print alike)
            v = ast.copy_location(ast.Call(ast.Name("float", ast.Load()), [v], []), v)
        if self.is_int(ctx, v):
            ctx.ints.add(name)
        else:
            ctx.ints.discard(name)
        if self.floaty(ctx, v):
            ctx.floats.add(name)
        else:
            ctx.floats.discard(name)
        # objects that only exist in Python: criterions, activation modules, loaders, lambdas
        if isinstance(v, ast.Lambda):
            ctx.aliases[name] = ("lambda", v)
            return
        if isinstance(v, ast.Call):
            last = (dotted(v.func) or "").split(".")[-1]
            if last in LOSS_MODULES:
                ctx.aliases[name] = ("loss", LOSS_MODULES[last])
                return
            if last in ACT_MODULES and not v.args:
                ctx.aliases[name] = ("act", ACT_MODULES[last])
                return
            if last == "TensorDataset":
                ctx.aliases[name] = ("dataset", v.args)
                return
            if last == "DataLoader":
                ctx.aliases[name] = ("loader", v)
                return
            if last in ("Generator", "default_rng", "RandomState"):
                ctx.aliases[name] = ("gen", None)
                return
            if isinstance(v.func, ast.Attribute) and v.func.attr == "manual_seed":
                ctx.aliases[name] = ("gen", None)
                return
            if isinstance(v.func, ast.Attribute) and v.func.attr == "argmax" and lib_name(v.func) is None:
                ctx.argmax[name] = self.ex(ctx, v.func.value)
            if lib_name(v.func) == "argmax" and v.args:
                ctx.argmax[name] = self.ex(ctx, v.args[0])
        if isinstance(v, ast.Constant) and v.value is None:
            v = self.placeholder(ctx, name, line, t)
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and -1 in self.fn_hist.get(v.func.id, ()):
            ctx.histlists.add(name)
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and -1 in self.fn_vlist.get(v.func.id, ()):
            ctx.vlists.add(name)
        torch_made = isinstance(v, ast.Call) and (dotted(v.func) or "").split(".")[0] == "torch" or (
            isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr in ("float", "long", "to", "cuda"))
        if not torch_made and self.is_numpy(ctx, v):
            ctx.np_names.add(name)
        else:
            ctx.np_names.discard(name)
        if self.is_vector(ctx, v):
            ctx.vectors.add(name)
        else:
            ctx.vectors.discard(name)
        ctx.grids.pop(name, None)
        made = self.vector_list(ctx, v) if isinstance(v, ast.BinOp) else None
        if made is not None:                       # [0.0] * n -> np.zeros(n) (+ c)
            v = made.left if isinstance(made, ast.BinOp) else made
        if isinstance(v, ast.Call) and lib_name(v.func) in ("zeros", "ones") and v.args:
            sizes = list(v.args[0].elts) if len(v.args) == 1 and isinstance(v.args[0], (ast.Tuple, ast.List)) else list(v.args)
            if 1 <= len(sizes) <= 2 and all(not isinstance(d, ast.Constant) or self.int_literal(d) for d in sizes):
                ctx.grids[name] = [self.ex(ctx, d) for d in sizes]
        if isinstance(v, ast.Compare) and len(v.ops) == 1:
            ctx.masks.add(name)
        if any(isinstance(c, ast.Call) and lib_name(c.func) == "arange" for c in trees.walk(v)):
            ctx.arrays.add(name)
        parts = self.seq_part(ctx, v)
        if parts is not None and len(parts) == 1:     # lin1 = autoencoder[0]
            kind, n = parts[0]
            ctx.aliases[name] = ("field", f"{self.ex(ctx, v.value)}.{n}") if kind == "field" else ("act", n)
            return
        if parts:                                     # encoder = autoencoder[:3]
            ctx.aliases[name] = ("parts", (v, parts))
            return
        if (isinstance(v, ast.Call) and lib_name(v.func) == "ModuleList" and len(v.args) == 1
                and isinstance(v.args[0], (ast.List, ast.Tuple)) and v.args[0].elts
                and all(isinstance(x, ast.Name) and x.id in ctx.model_of for x in v.args[0].elts)):
            ctx.aliases[name] = ("params", [x.id for x in v.args[0].elts])     # both = nn.ModuleList([enc, dec])
            return
        if self.param_models(ctx, v):
            ctx.aliases[name] = ("params", self.param_models(ctx, v))
            return
        if isinstance(v, ast.List) and not v.elts and any(
                isinstance(w, ast.With) and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                                                and c.func.attr == "append" and isinstance(c.func.value, ast.Name)
                                                and c.func.value.id == name for c in trees.walk(w))
                and any(isinstance(c, ast.Call) and dotted(c.func) == "open" for c in trees.walk(w))
                for b in ctx.body for w in trees.walk(b)):
            ctx.pending.add(name)          # filled by a csv loop below (csv_with)
            return
        if isinstance(v, ast.List) and not v.elts and self.running_list(ctx, name):
            ctx.runlists.add(name)
            for part, zero in (("__sum", "0.0"), ("__n", "0")):
                ctx.vars.add(name + part)
                self.emit_assign(ctx, name + part, zero, ind, line)
            ctx.floats.add(name + "__sum")
            ctx.ints.add(name + "__n")
            return
        if isinstance(v, ast.List) and not v.elts and self.hist_list(ctx, name):
            ctx.histlists.add(name)
            n = self.hist_length(ctx, name)
            if n is not None:
                ctx.histlen[name] = n
            self.flush(ctx, ind, line)
            k = ctx_bind(ctx, name)
            ctx.vars.add(name)
            ctx.declared.add(name)
            self.emit(ind, f"var {k}: Tensor[f32, ?] = zeros([0])", line)
            return
        if self.const_list(v) and sum(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name
                                      for b in ctx.body for n in trees.walk(b)) == 1:
            ctx.aliases[name] = ("list", v)      # lrs = [0.03, 0.003] ... for lr in lrs
            return
        if isinstance(v, ast.List) and not v.elts and self.value_list(ctx, name):
            ctx.vlists.add(name)          # results = []; results.append((acc, lr, e)); for a, l, e in results
            self.flush(ctx, ind, line)
            k = ctx_bind(ctx, name)
            ctx.vars.add(name)
            ctx.declared.add(name)
            self.emit(ind, f"var {k} = []", line)
            return
        if isinstance(v, (ast.List, ast.Dict, ast.ListComp, ast.DictComp, ast.Set)) and not (
                isinstance(v, ast.DictComp) and "state_dict" in ast.dump(v)):
            raise Unsupported(v, "a list or dict as a value (Aleron has no lists as values)",
                              "keep the running best in variables, or build tensors with torch.cat/torch.stack")
        val = self.ex(ctx, v)
        self.emit_assign(ctx, name, val, ind, line)

    def emit_assign(self, ctx: Ctx, name: str, val: str, ind: int, line: int, flush: bool = True) -> None:
        if flush:
            self.flush(ctx, ind, line)
        if name in ctx.vars and (name, line) not in ctx.fresh:
            if name in ctx.declared:
                self.emit(ind, f"{ctx.names[name]} = {val}", line)
            else:
                k = ctx_bind(ctx, name)
                ctx.declared.add(name)
                if re.fullmatch(r"-?[0-9]+", val) and self.becomes_float(ctx, name):
                    val += ".0"          # total = 0 ... total += loss.item(): a Float from the start
                    ctx.ints.discard(name)
                self.emit(ind, f"var {k} = {val}", line)
            return
        k = ctx_bind(ctx, name)
        if name in ctx.argmax:
            ctx.argmax_k.add(k)
        m = re.fullmatch(r"([A-Z]\w*)\(seed=[0-9]+\)", val)
        if m:
            ctx.model_of[name] = m.group(1)
        elif val in ctx.composites:
            ctx.model_of[name] = ctx.composites[val]
        else:
            ctx.model_of.pop(name, None)
        self.emit(ind, f"let {k} = {val}", line)

    def placeholder(self, ctx: Ctx, name: str, line: int, node):
        """best_state = None ... best_state = copy.deepcopy(model.state_dict()): start from a copy of the model."""
        def is_copy(v) -> bool:
            return (isinstance(v, ast.Call) and (dotted(v.func) or "").split(".")[-1] == "deepcopy"
                    or isinstance(v, ast.DictComp) and "state_dict" in ast.dump(v))
        later = []
        for a in trees.walk(self.tree):
            if not (isinstance(a, ast.Assign) and a.lineno > line and len(a.targets) == 1):
                continue
            t, v = a.targets[0], a.value
            if isinstance(t, ast.Name) and t.id == name and is_copy(v):
                later.append((a.lineno, v))
            if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) and len(t.elts) == len(v.elts):
                later += [(a.lineno, x) for n, x in zip(t.elts, v.elts) if isinstance(n, ast.Name) and n.id == name and is_copy(x)]
        if later:
            v = min(later, key=lambda p: p[0])[1]
            pre = list(ctx.pre)
            try:
                self.ex(ctx, v)
                ctx.copies.add(name)
                return v
            except Unsupported:
                pass
            finally:
                ctx.pre = pre
            # best_m = None ... m = nn.Sequential(...) in the loop ... best_m = copy.deepcopy(m): a model built
            # the same way (its weights are replaced before any read)
            src = v.args[0] if isinstance(v, ast.Call) and len(v.args) == 1 and isinstance(v.args[0], ast.Name) else None
            made = [a.value for a in trees.walk(self.tree) if src is not None and isinstance(a, ast.Assign)
                    and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name) and a.targets[0].id == src.id
                    and isinstance(a.value, ast.Call)]
            if len(made) == 1:
                site = self.site
                try:
                    if re.fullmatch(r"([A-Z]\w*)\(seed=[0-9]+\)", self.ex(ctx, made[0])):
                        self.site = site
                        return made[0]
                except Unsupported:
                    pass
                finally:
                    ctx.pre = pre
                self.site = site
        zero = self.scalar_zero(name, line)
        if zero is not None:      # best_lr = None ... best_lr = lr (a number chosen later): start from 0
            self.notes.append(f"line {line}: `{name} = None` starts as {zero.value} (Aleron has no null)")
            return zero
        raise Unsupported(node, "None (Aleron has no null)", "start with a value of the same type: best = -1.0")

    def scalar_zero(self, name: str, line: int):
        """`name = None` whose every later assignment is a number of one kind -> 0 / 0.0 (None if unsure)."""
        loopvar = {}
        items = []          # (loop variable, list it walks)
        for f in trees.walk(self.tree):
            if isinstance(f, ast.For) and isinstance(f.target, ast.Tuple) and len(f.target.elts) == 2 \
                    and isinstance(f.iter, ast.Call) and isinstance(f.iter.func, ast.Name) and f.iter.func.id == "enumerate" \
                    and isinstance(f.target.elts[0], ast.Name):
                loopvar[f.target.elts[0].id] = int        # for e, acc in enumerate(curve, start=1): e is an int
                src = f.iter.args[0] if f.iter.args else None
                if isinstance(src, ast.Name) and src.id in self.const_lists and isinstance(f.target.elts[1], ast.Name):
                    elts = self.const_lists[src.id].elts     # for i, lr in enumerate(LRS): lr is a number
                    if all(isinstance(x, ast.Constant) and type(x.value) in (int, float) for x in elts):
                        loopvar[f.target.elts[1].id] = float if any(isinstance(x.value, float) for x in elts) else int
                elif isinstance(src, ast.Name) and isinstance(f.target.elts[1], ast.Name):
                    items.append((f.target.elts[1].id, src.id))   # for ep, acc in enumerate(scores): what was appended
            if isinstance(f, ast.For) and isinstance(f.target, ast.Name):
                it = f.iter
                if isinstance(it, ast.Name) and it.id in self.const_lists:
                    it = self.const_lists[it.id]
                if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
                    loopvar[f.target.id] = int
                elif isinstance(it, (ast.List, ast.Tuple)) and it.elts and all(
                        isinstance(x, ast.Constant) and type(x.value) in (int, float) for x in it.elts):
                    loopvar[f.target.id] = float if any(isinstance(x.value, float) for x in it.elts) else int

        def kind(v, seen=()):
            if isinstance(v, ast.Constant) and type(v.value) in (int, float):
                return type(v.value)
            if isinstance(v, ast.Name):
                if v.id in loopvar:
                    return loopvar[v.id]
                if v.id in seen:
                    return None
                ks = {kind(a.value, seen + (v.id,)) for a in trees.walk(self.tree) if isinstance(a, ast.Assign)
                      and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name) and a.targets[0].id == v.id}
                return ks.pop() if len(ks) == 1 else None      # acc = (...).mean().item(): a Float
            if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Div):
                return float
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "item" \
                    and isinstance(v.func.value, ast.Call) and isinstance(v.func.value.func, ast.Attribute) \
                    and v.func.value.func.attr == "mean":
                return float
            if isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id in self.const_lists:
                elts = self.const_lists[v.value.id].elts      # LRS[i]
                return float if any(isinstance(x, ast.Constant) and isinstance(x.value, float) for x in elts) else int
            if isinstance(v, ast.BinOp) and isinstance(v.op, (ast.Add, ast.Sub, ast.Mult)):
                a, b = kind(v.left), kind(v.right)
                return None if a is None or b is None else (float if float in (a, b) else int)
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in ("int", "float"):
                return int if v.func.id == "int" else float
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name):
                return self.returns(v.func.id)          # best_test = accuracy(...) with `return x.item()`
            return None
        for var, lst in items:          # the kind of every item appended to that list (by name, in any function)
            ks = {kind(c.args[0]) for c in trees.walk(self.tree) if isinstance(c, ast.Call) and len(c.args) == 1
                  and isinstance(c.func, ast.Attribute) and c.func.attr == "append"
                  and isinstance(c.func.value, ast.Name) and c.func.value.id == lst}
            if len(ks) == 1 and None not in ks:
                loopvar[var] = ks.pop()
        kinds = set()
        for a in trees.walk(self.tree):
            if isinstance(a, ast.Assign) and a.lineno > line and any(
                    isinstance(t, ast.Name) and t.id == name for t in a.targets):
                kinds.add(kind(a.value))
            if isinstance(a, ast.Assign) and a.lineno > line and len(a.targets) == 1 \
                    and isinstance(a.targets[0], ast.Tuple) and isinstance(a.value, ast.Tuple) \
                    and len(a.targets[0].elts) == len(a.value.elts):
                for t, v in zip(a.targets[0].elts, a.value.elts):      # best_acc, best_lr = acc, lr
                    if isinstance(t, ast.Name) and t.id == name:
                        kinds.add(kind(v))
            if isinstance(a, ast.Compare) and any(isinstance(x, ast.Name) and x.id == name
                                                  for x in [a.left] + a.comparators) and any(
                    isinstance(x, ast.Constant) and x.value is None for x in [a.left] + a.comparators):
                return None      # `name is None` is tested: 0 would change what the program does
        if len(kinds) == 1 and None not in kinds:
            return ast.Constant(0.0 if float in kinds else 0)
        return None

    def running_list(self, ctx: Ctx, name: str) -> bool:
        """`xs` is only ever `xs = []`, `xs.append(v)` and read with sum(xs) / len(xs) / np.mean(xs)."""
        ok_parents = set()
        tree = ast.Module(body=list(ctx.body), type_ignores=[])
        for n in trees.walk(tree):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                if not (isinstance(n.value, ast.List) and not n.value.elts):
                    return False
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                    and n.func.value.id == name:
                if n.func.attr != "append" or len(n.args) != 1:
                    return False
                ok_parents.add(id(n.func.value))
            if isinstance(n, ast.Call) and len(n.args) == 1 and isinstance(n.args[0], ast.Name) and n.args[0].id == name:
                f = (dotted(n.func) or "").split(".")[-1]
                if f not in ("sum", "len", "mean", "fmean"):
                    return False
                ok_parents.add(id(n.args[0]))
        for n in trees.walk(tree):
            if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) and id(n) not in ok_parents:
                return False
        return True

    HIST_READS = {"len", "max", "min", "sum", "mean", "fmean", "argmax", "argmin", "tensor", "array"}

    def hist_list(self, ctx: Ctx, name: str) -> bool:
        """`xs = []`, `xs.append(number)`, read as xs[i] / len(xs) / max(xs) / np.argmax(xs) / passed on as a whole:
        a 1-D tensor that grows (var xs: Tensor[f32, ?])."""
        tree = ast.Module(body=list(ctx.body), type_ignores=[])
        appended = False
        for n in trees.walk(tree):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                if not (isinstance(n.value, ast.List) and not n.value.elts):
                    return False
            if isinstance(n, (ast.AugAssign, ast.AnnAssign)) and isinstance(n.target, ast.Name) and n.target.id == name:
                return False
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == name and (
                    not isinstance(n.ctx, ast.Load) or isinstance(n.slice, ast.Slice)):
                return False
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                    and n.func.value.id == name:
                if n.func.attr != "append" or len(n.args) != 1:
                    return False
                a = n.args[0]
                if self.is_int(ctx, a):      # a history of ints would print as floats
                    return False
                if isinstance(a, (ast.List, ast.Tuple, ast.Dict)) or (
                        isinstance(a, ast.Call) and (dotted(a.func) or "").split(".")[-1] in ("clone", "detach", "copy")):
                    return False
                appended = True
            if isinstance(n, ast.Call) and any(isinstance(x, ast.Name) and x.id == name for x in n.args):
                f = (dotted(n.func) or "").split(".")[-1]
                if f in ("cat", "stack", "concatenate", "zip", "enumerate", "sorted", "reversed", "vstack"):
                    return False
            if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.iter, ast.Name) and n.iter.id == name:
                return False
        # never appended to (a specialized function that skips the evaluation) but returned: an empty history
        returned = any(isinstance(n, ast.Return) and n.value is not None and any(
            isinstance(x, ast.Name) and x.id == name for x in trees.walk(n.value)) for n in trees.walk(tree))
        return appended or returned

    def value_list(self, ctx: Ctx, name: str) -> bool:
        """`xs = []` filled with xs.append(v) and read only as xs[i], xs[a:b], len/max/min/sum(xs), `for v in xs`,
        `for i, v in enumerate(xs)` or returned: a Aleron List (var xs = []; xs = push(xs, v))."""
        tree = ast.Module(body=list(ctx.body), type_ignores=[])
        parent = {}
        for n in trees.walk(tree):
            for c in ast.iter_child_nodes(n):
                parent[id(c)] = n
        appended = False
        for n in trees.walk(tree):
            if not (isinstance(n, ast.Name) and n.id == name):
                continue
            p = parent.get(id(n))
            if isinstance(n.ctx, ast.Store):
                if not (isinstance(p, ast.Assign) and len(p.targets) == 1 and isinstance(p.value, ast.List)
                        and not p.value.elts):
                    return False
                continue
            if isinstance(p, ast.Attribute) and p.attr == "append":
                call = parent.get(id(p))
                if not (isinstance(call, ast.Call) and call.func is p and len(call.args) == 1 and not call.keywords
                        and isinstance(parent.get(id(call)), ast.Expr)):
                    return False
                appended = True
            elif isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.args == [n] and not p.keywords \
                    and p.func.id in ("len", "max", "min", "sum"):
                pass
            elif isinstance(p, ast.Subscript) and p.value is n and isinstance(p.ctx, ast.Load) and not (
                    isinstance(p.slice, ast.Slice) and p.slice.step is not None) and not isinstance(p.slice, ast.Tuple):
                pass
            elif isinstance(p, ast.For) and p.iter is n:
                pass
            elif isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id == "enumerate" \
                    and p.args == [n] and isinstance(parent.get(id(p)), ast.For) and parent[id(p)].iter is p:
                pass
            elif isinstance(p, ast.Return) or isinstance(p, ast.Tuple) and isinstance(parent.get(id(p)), ast.Return):
                pass
            else:
                return False
        return appended

    def hist_length(self, ctx: Ctx, name: str):
        """`for epoch in range(N): ... name.append(v)` (one append, straight in the loop body, the only one): N."""
        appends = [n for b in ctx.body for n in trees.walk(b) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and n.func.attr == "append"
                   and isinstance(n.func.value, ast.Name) and n.func.value.id == name]
        if len(appends) != 1:
            return None
        for f in (n for b in ctx.body for n in trees.walk(b) if isinstance(n, ast.For)):
            def flat(stmts):        # the loop body, through `with torch.no_grad():` blocks
                for st in stmts:
                    yield st
                    if isinstance(st, ast.With):
                        yield from flat(st.body)
            direct = any(isinstance(st, ast.Expr) and st.value is appends[0] for st in flat(f.body))
            it = f.iter
            if direct and isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" \
                    and len(it.args) == 1 and not any(isinstance(n, (ast.Break, ast.Continue, ast.Return))
                                                       for n in trees.walk(f)):
                return it.args[0]
        return None

    def hist_value(self, ctx: Ctx, name: str) -> str:
        """The history as a whole: with its length when it is known (so it adds to a zeros(N))."""
        k = ctx.names[name]
        if name in ctx.histlen:
            return f"reshape({k}, [{self.ex(ctx, ctx.histlen[name])}])"
        return k

    def hist_read(self, ctx: Ctx, e: ast.Call) -> str | None:
        """len(xs) / max(xs) / np.argmax(xs) / torch.tensor(xs) of a growing history tensor."""
        if not (len(e.args) == 1 and isinstance(e.args[0], ast.Name) and e.args[0].id in ctx.histlists):
            return None
        f = (dotted(e.func) or "").split(".")[-1]
        k = self.ex(ctx, e.args[0])
        if f == "len":
            return f"rows({k})"
        if f in ("max", "min", "sum", "mean", "fmean"):
            return f"item({'mean' if f == 'fmean' else f}({k}))"
        if f in ("argmax", "argmin"):
            return f"item({f}({k}, dim=0))"
        if f in ("tensor", "array"):
            return self.hist_value(ctx, e.args[0].id)
        return None

    def running_read(self, ctx: Ctx, f: str, name: str) -> str:
        total = self.name(ctx, ast.Name(name + "__sum", ast.Load()))
        count = self.name(ctx, ast.Name(name + "__n", ast.Load()))
        if f == "sum":
            return total
        if f == "len":
            return count
        return f"{total} / float({count})"

    def becomes_float(self, ctx: Ctx, name: str) -> bool:
        """Some later assignment to `name` gives a float (a float literal, .item(), /, float(...))."""
        def floaty(v) -> bool:
            for n in trees.walk(v):
                if isinstance(n, ast.Constant) and isinstance(n.value, float):
                    return True
                if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                    return True
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "item":
                    return not self.is_int(ctx, n)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "float":
                    return True
            return False
        for st in trees.walk(ast.Module(body=list(ctx.body), type_ignores=[])):
            if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name) and st.target.id == name and floaty(st.value):
                return True
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in st.targets) and floaty(st.value):
                return True
        return False

    def branch_outputs(self, ctx: Ctx, st: ast.If) -> list:
        """Names that every branch of an if/elif/else assigns (or the branch stops), not bound before it, and
        read after it: `if a > b: best = 0.03 else: best = 0.003`; the if then gives their values."""
        def assigned(stmts) -> set | None:
            if stmts and self.stops(stmts[-1]) or stmts and isinstance(stmts[-1], ast.Break):
                return None                      # leaves: assigns everything as far as later code knows
            if len(stmts) == 1 and isinstance(stmts[0], ast.If):
                return both(stmts[0])
            out = set()
            for x in stmts:
                for t in (x.targets if isinstance(x, ast.Assign) else []):
                    for n in trees.walk(t):
                        if isinstance(n, ast.Name):
                            out.add(n.id)
            return out

        def both(i: ast.If) -> set:
            if not i.orelse:
                return set()
            a, b = assigned(i.body), assigned(i.orelse)
            if a is None and b is None:
                return set()
            return b if a is None else a if b is None else a & b
        end = getattr(st, "end_lineno", st.lineno)
        later = {n.id for b in ctx.body for n in trees.walk(b)
                 if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.lineno > end}
        return sorted(n for n in both(st) if n not in ctx.names and n in later and n not in ctx.aliases
                      and n not in ctx.runlists and n not in ctx.histlists)

    def if_stmt(self, ctx: Ctx, st: ast.If, ind: int, is_main: bool, prefix: str = "if", outs=None) -> None:
        if prefix == "if" and outs is None and isinstance(st.test, ast.Compare) and len(st.test.ops) == 1 \
                and isinstance(st.test.ops[0], ast.IsNot) and isinstance(st.test.left, ast.Name) \
                and st.test.left.id in ctx.copies and isinstance(st.test.comparators[0], ast.Constant) \
                and st.test.comparators[0].value is None:
            # if best_state is not None: model.load_state_dict(best_state) -- it is set (a copy from the start)
            self.body(ctx, st.body, ind, top=False, is_main=is_main)
            return
        c = self.ex(ctx, st.test)
        self.flush(ctx, ind, st.lineno)
        top = outs is None
        if top:
            outs = self.branch_outputs(ctx, st)
            if outs:
                tmp = [self.fresh(ctx, "b") for _ in outs]
                lhs = tmp[0] if len(tmp) == 1 else "(" + ", ".join(tmp) + ")"
                prefix = f"let {lhs} = if"
        self.emit(ind, f"{prefix} {c} {{", st.lineno)
        saved = dict(ctx.names)
        decl0 = set(ctx.declared)

        def give(stmts):          # the branch's values of the outputs, as the block's value
            if outs and not (stmts and (self.stops(stmts[-1]) or isinstance(stmts[-1], ast.Break))):
                vals = [ctx.names.get(n, "0") for n in outs]
                self.emit(ind + 1, vals[0] if len(vals) == 1 else "(" + ", ".join(vals) + ")", stmts[-1].lineno)
        self.body(ctx, st.body, ind + 1)
        give(st.body)
        ctx.names = keep_vars(ctx, saved)
        if outs:      # a branch's own declarations end with it
            ctx.declared = set(decl0)
            for n in outs:
                ctx.names.pop(n, None)
        if st.orelse:
            if len(st.orelse) == 1 and isinstance(st.orelse[0], ast.If):
                self.emit(ind, "} else {", st.orelse[0].lineno)
                self.if_stmt(ctx, st.orelse[0], ind + 1, is_main, outs=outs)
                self.emit(ind, "}", st.lineno)
            else:
                self.emit(ind, "} else {", st.orelse[0].lineno)
                self.body(ctx, st.orelse, ind + 1)
                give(st.orelse)
                ctx.names = keep_vars(ctx, saved)
                if outs:
                    ctx.declared = set(decl0)
                    for n in outs:
                        ctx.names.pop(n, None)
                self.emit(ind, "}", st.lineno)
        else:
            self.emit(ind, "}", st.lineno)
        if top and outs:
            for n, t in zip(outs, tmp):
                self.emit_assign(ctx, n, t, ind, st.lineno, flush=False)

    def indexed_loop(self, ctx: Ctx, st: ast.For):
        """`for x in xs` / `for i, x in enumerate(xs, start=s)` over a history, a vector or a constant list ->
        `for k in range(n): (i = k + s;) x = xs[k]` (None if not one of these)."""
        it, tgt = st.iter, st.target
        index = None
        start = 0
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "enumerate" and len(it.args) == 1:
            if not (isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2 and all(isinstance(t, ast.Name) for t in tgt.elts)):
                return None
            sv = kw(it, "start", 1)
            start = self.const_value(sv) if sv is not None else 0
            if not isinstance(start, int):
                return None
            index, tgt, it = tgt.elts[0].id, tgt.elts[1], it.args[0]
        lo = None
        if index is None and isinstance(it, ast.Subscript) and isinstance(it.value, ast.Name) \
                and it.value.id in ctx.vlists and isinstance(it.slice, ast.Slice) and it.slice.step is None \
                and it.slice.upper is None and it.slice.lower is not None:
            lo, it = it.slice.lower, it.value          # for acc, lr, e in results[1:]
        listy = isinstance(it, ast.Name) and it.id in ctx.vlists
        if not (isinstance(tgt, ast.Name) or listy and isinstance(tgt, ast.Tuple)
                and all(isinstance(t, ast.Name) for t in tgt.elts)) or not isinstance(it, ast.Name):
            return None
        xs = it.id
        if xs in ctx.histlists or xs in ctx.vectors or listy:
            n = ast.Call(ast.Name("len", ast.Load()), [ast.Name(xs, ast.Load())], [])
        elif xs not in ctx.names and xs in self.const_lists:
            n = ast.Constant(len(self.const_lists[xs].elts))
        else:
            return None
        tname = tgt.id if isinstance(tgt, ast.Name) else "_".join(t.id for t in tgt.elts)
        k = index if index is not None and start == 0 else f"_{tname}_k"
        body = []
        if index is not None and start != 0:
            body.append(ast.Assign([ast.Name(index, ast.Store())],
                                   ast.BinOp(ast.Name(k, ast.Load()), ast.Add(), ast.Constant(start))))
        tstore = ast.Name(tgt.id, ast.Store()) if isinstance(tgt, ast.Name) else ast.Tuple(
            [ast.Name(t.id, ast.Store()) for t in tgt.elts], ast.Store())
        body.append(ast.Assign([tstore], ast.Subscript(ast.Name(xs, ast.Load()), ast.Name(k, ast.Load()), ast.Load())))
        for b in body:
            ast.copy_location(b, st)
        bounds = [n] if lo is None else [lo, n]
        loop = ast.For(ast.Name(k, ast.Store()), ast.Call(ast.Name("range", ast.Load()), bounds, []), body + st.body, [])
        ast.fix_missing_locations(ast.copy_location(loop, st))
        for c in trees.walk(loop):
            for g in ast.iter_child_nodes(c):
                self.parents.setdefault(id(g), c)
        self.parents[id(loop)] = self.parents.get(id(st))
        ctx.loads |= {tgt.id} if isinstance(tgt, ast.Name) else {t.id for t in tgt.elts}
        if index is not None:
            ctx.loads.add(index)
        return loop

    def for_stmt(self, ctx: Ctx, st: ast.For, ind: int, is_main: bool) -> None:
        if st.orelse:
            raise Unsupported(st, "for ... else")
        it, tgt, line = st.iter, st.target, st.lineno
        if (isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr == "parameters"
                and isinstance(tgt, ast.Name) and all(
                    isinstance(b, ast.Expr) and isinstance(b.value, ast.Call) and isinstance(b.value.func, ast.Attribute)
                    and b.value.func.attr == "requires_grad_"
                    or isinstance(b, ast.Assign) and isinstance(b.targets[0], ast.Attribute)
                    and b.targets[0].attr == "requires_grad" for b in st.body)):
            self.notes.append(f"line {line}: freezing needs nothing in Aleron: a step only updates its optimizer's model")
            return
        saved = dict(ctx.names)
        # for b in self.blocks: unrolled
        if (isinstance(it, ast.Attribute) and isinstance(it.value, ast.Name) and it.value.id == "self"
                and ctx.model and it.attr in ctx.model.lists):
            if not isinstance(tgt, ast.Name):
                raise Unsupported(st, "unpacking over a ModuleList")
            for fname in ctx.model.lists[it.attr]:
                ctx.aliases[tgt.id] = ("field", f"self.{fname}")
                self.body(ctx, st.body, ind)
            ctx.aliases.pop(tgt.id, None)
            return
        # for xb, yb in loader:
        if isinstance(it, ast.Name) and ctx.aliases.get(it.id, ("",))[0] == "loader" or (
                isinstance(it, ast.Call) and (dotted(it.func) or "").endswith("DataLoader")):
            loader = ctx.aliases[it.id][1] if isinstance(it, ast.Name) else it
            head = self.batches(ctx, loader, tgt)
            self.emit(ind, f"for {head} {{", line)
            self.body(ctx, st.body, ind + 1)
            ctx.names = keep_vars(ctx, saved)
            self.emit(ind, "}", line)
            return
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
            if not isinstance(tgt, ast.Name):
                raise Unsupported(st, "unpacking a range")
            args = it.args
            a, b, s = (None, args[0], None) if len(args) == 1 else (args[0], args[1], args[2] if len(args) > 2 else None)
            lo = self.ex(ctx, a) if a is not None else "0"
            hi = self.ex(ctx, b)
            self.flush(ctx, ind, line)
            sv = self.const_value(s) if s is not None else 1
            if sv is not None and sv < 1:
                raise Unsupported(s, "a range step that is not positive")
            step = str(int(sv)) if sv is not None else self.atom(ctx, s)
            var = "_" if tgt.id == "_" else None
            ctx.ints.add(tgt.id)
            if step == "1":
                k = ctx_bind(ctx, tgt.id) if var is None else self.fresh(ctx, "i")
                self.emit(ind, f"for {k} in {lo}..{hi} {{", line)
                ctx.loops.append(k)
                self.body(ctx, st.body, ind + 1)
            else:
                ix = self.fresh(ctx, "i")
                hi = self.atom(ctx, b)
                span = f"({hi} - {self.atom(ctx, a)})" if lo != "0" else hi
                if isinstance(b, ast.BinOp):
                    # range(0, n - B + 1, B): the stop already leaves room for a whole batch; Python's count
                    count = f"({span} + {step} - 1) / {step}"
                else:
                    count = f"{span} / {step}"     # range(0, n, B): a last partial batch is dropped
                self.emit(ind, f"for {ix} in 0..{count} {{", line)
                self.notes.append(f"line {line}: range(..., {step}) drops a last partial step (batches have exactly {step} rows)")
                k = ctx_bind(ctx, tgt.id)
                self.emit(ind + 1, f"let {k} = {lo + ' + ' if lo != '0' else ''}{ix} * {step}", line)
                ctx.loops.append(ix)
                self.body(ctx, st.body, ind + 1)
            ctx.loops.pop()
            ctx.names = keep_vars(ctx, saved)
            self.emit(ind, "}", line)
            return
        if isinstance(it, ast.Name) and it.id not in ctx.names and it.id in self.const_lists:
            it = self.const_lists[it.id]
        elif isinstance(it, ast.Name) and ctx.aliases.get(it.id, ("",))[0] == "list":
            it = ctx.aliases[it.id][1]
        if isinstance(it, (ast.List, ast.Tuple)):
            if not isinstance(tgt, ast.Name):
                raise Unsupported(st, "unpacking over a list", "loop over one value per item")
            vals = [self.ex(ctx, x) for x in it.elts]
            if all(self.is_int(ctx, x) for x in it.elts):
                ctx.ints.add(tgt.id)
            else:
                ctx.ints.discard(tgt.id)
                ctx.floats.add(tgt.id)
                vals = [self.as_float(x, v, ctx) for x, v in zip(it.elts, vals)]
            k = ctx_bind(ctx, tgt.id)
            self.emit(ind, f"for {k} in [{', '.join(vals)}] {{", line)
            self.body(ctx, st.body, ind + 1)
            ctx.names = keep_vars(ctx, saved)
            self.emit(ind, "}", line)
            return
        indexed = self.indexed_loop(ctx, st)
        if indexed is not None:      # for acc in curve / for e, acc in enumerate(curve, start=1): by index
            return self.for_stmt(ctx, indexed, ind, is_main)
        raise Unsupported(it, "a for loop over something other than range(...), a literal list, a DataLoader or a ModuleList",
                          "loop over range(n) and index, or over a literal list of values")

    def batches(self, ctx: Ctx, loader: ast.Call, tgt) -> str:
        ds = loader.args[0] if loader.args else kw(loader, "dataset")
        if isinstance(ds, ast.Name) and ctx.aliases.get(ds.id, ("",))[0] == "dataset":
            tensors = ctx.aliases[ds.id][1]
        elif isinstance(ds, ast.Call) and (dotted(ds.func) or "").endswith("TensorDataset"):
            tensors = ds.args
        else:
            raise Unsupported(loader, "a DataLoader over something other than TensorDataset(x, y)",
                              "DataLoader(TensorDataset(x, y), batch_size=B, shuffle=True)")
        bs = kw(loader, "batch_size", 1)
        if bs is None:
            raise Unsupported(loader, "DataLoader without batch_size")
        shuffle = kw(loader, "shuffle")
        shuf = isinstance(shuffle, ast.Constant) and shuffle.value is True
        xs = [self.ex(ctx, x) for x in tensors]
        if not isinstance(tgt, (ast.Tuple, ast.List)) or len(tgt.elts) != len(xs) or not all(isinstance(x, ast.Name) for x in tgt.elts):
            raise Unsupported(tgt, "unpack each batch into one name per tensor: for xb, yb in loader")
        ks = [ctx_bind(ctx, x.id) for x in tgt.elts]
        drop = kw(loader, "drop_last")
        if not (isinstance(drop, ast.Constant) and drop.value is True):
            self.notes.append(f"line {loader.lineno}: Aleron's batches drop a last partial batch (drop_last=True)")
        data = f"({', '.join(xs)})" if len(xs) > 1 else xs[0]
        names = f"({', '.join(ks)})" if len(ks) > 1 else ks[0]
        seed = f", seed={self.seed(ctx)}" if shuf else ""
        return f"{names} in batches({data}, size={self.ex(ctx, bs)}{seed})"

    def seed(self, ctx: Ctx) -> str:
        self.site += 1
        base = self.site * 1000
        if ctx.loops:
            return f"{ctx.loops[-1]} + {base}"
        return str(base)

    # ------------------------------------------------------------------ expressions
    def ex(self, ctx: Ctx, e) -> str:
        if isinstance(e, (ast.BinOp, ast.ListComp)):
            r = self.vector_list(ctx, e)
            if r is not None:
                return self.ex(ctx, r)
        if isinstance(e, ast.ListComp):
            r = self.row_comp(ctx, e)
            if r is not None:
                return r
        if isinstance(e, ast.Constant):
            if isinstance(e.value, bool):
                return "true" if e.value else "false"
            if isinstance(e.value, (int, float)):
                return self.lit(e.value)
            if isinstance(e.value, str):
                try:
                    return self.kstr(e.value)
                except Unsupported as u:
                    raise Unsupported(e, u.msg, u.fix)
            if e.value is None:
                raise Unsupported(e, "None (Aleron has no null)", "use a value of the right type")
            raise Unsupported(e, f"the constant {e.value!r}")
        if isinstance(e, ast.JoinedStr):
            return self.fstring(ctx, e)
        if isinstance(e, ast.Name):
            return self.name(ctx, e)
        if isinstance(e, ast.Attribute):
            return self.attribute(ctx, e)
        if isinstance(e, ast.BinOp):
            return self.binop(ctx, e)
        if isinstance(e, ast.UnaryOp):
            if isinstance(e.op, ast.USub):
                cv = self.const_value(e, self.env(ctx))
                if cv is not None:
                    return self.lit(cv)
                return f"-{self.atom(ctx, e.operand)}"
            if isinstance(e.op, ast.Not):
                return f"not {self.atom(ctx, e.operand)}"
            if isinstance(e.op, ast.UAdd):
                return self.ex(ctx, e.operand)
            raise Unsupported(e, "the ~ operator")
        if isinstance(e, ast.BoolOp):
            op = "and" if isinstance(e.op, ast.And) else "or"
            return f" {op} ".join(self.atom(ctx, x) for x in e.values)
        if isinstance(e, ast.Compare):
            if len(e.ops) != 1:
                if all(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for o in e.ops):
                    parts, left = [], e.left
                    for o, r in zip(e.ops, e.comparators):
                        parts.append(self.ex(ctx, ast.copy_location(ast.Compare(left, [o], [r]), e)))
                        left = r
                    return " and ".join(f"({p})" for p in parts)
                raise Unsupported(e, "a chained comparison")
            op = e.ops[0]
            ops = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
            if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(e.left, ast.Name) and e.left.id in ctx.copies \
                    and isinstance(e.comparators[0], ast.Constant) and e.comparators[0].value is None:
                # best_state = None (a copy of the model here) ... if best_state is not None: load it. The loop
                # that sets it runs, so it is set; the start copy holds the model's weights otherwise
                return "true" if isinstance(op, ast.IsNot) else "false"
            if type(op) not in ops:
                raise Unsupported(e, f"the comparison `{type(op).__name__}` (is / in)", "compare values with == or <")
            def num(n):        # X.max() > 0 of a numpy array: a Python number
                if not self.np_total(ctx, n):
                    return n
                return ast.copy_location(ast.Call(ast.Name("float", ast.Load()), [n], []), n)
            e = ast.copy_location(ast.Compare(num(e.left), e.ops, [num(e.comparators[0])]), e)
            l, r = self.atom(ctx, e.left), self.atom(ctx, e.comparators[0])
            # Python compares an int with a float: a whole-number literal next to a float becomes a float literal
            if self.floaty(ctx, e.left) and self.int_literal(e.comparators[0]):
                r = r + ".0"
            elif self.floaty(ctx, e.comparators[0]) and self.int_literal(e.left):
                l = l + ".0"
            elif self.floaty(ctx, e.left) and self.is_int(ctx, e.comparators[0]):
                r = f"float({r})"        # x == int(x): Python compares the numbers
            elif self.floaty(ctx, e.comparators[0]) and self.is_int(ctx, e.left):
                l = f"float({l})"
            return f"{l} {ops[type(op)]} {r}"
        if isinstance(e, ast.IfExp):
            return f"if {self.ex(ctx, e.test)} {{ {self.ex(ctx, e.body)} }} else {{ {self.ex(ctx, e.orelse)} }}"
        if isinstance(e, ast.Tuple):
            return "(" + ", ".join(self.ex(ctx, x) for x in e.elts) + ")"
        if isinstance(e, ast.Subscript):
            return self.subscript(ctx, e)
        if isinstance(e, ast.Call):
            return self.call(ctx, e)
        if isinstance(e, ast.DictComp) and "state_dict" in ast.dump(e):
            m = next(n for n in trees.walk(e) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "state_dict")
            return f"copy({self.ex(ctx, m.func.value)})"
        if isinstance(e, (ast.List, ast.ListComp)):
            raise Unsupported(e, "a list as a value (Aleron has no lists as values)",
                              "lists only as torch.cat/torch.stack arguments or in `for v in [...]`")
        if isinstance(e, ast.Lambda):
            raise Unsupported(e, "a lambda that is not assigned to a name", "f = lambda t: ...; then call f(x)")
        raise Unsupported(e, f"`{type(e).__name__}` expressions")

    def env(self, ctx: Ctx) -> dict:
        return ctx.model.env if ctx.model else {}

    def atom(self, ctx: Ctx, e) -> str:
        s = self.ex(ctx, e)
        if isinstance(e, (ast.BinOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.UnaryOp)) and not re.fullmatch(r"-?[\w.]+", s):
            return f"({s})"
        return s

    def name(self, ctx: Ctx, e: ast.Name) -> str:
        n = e.id
        if n in ctx.names:
            return ctx.names[n]
        if n in ctx.aliases:
            kind, v = ctx.aliases[n]
            if kind in ("field", "rows"):
                return v
            raise Unsupported(e, f"`{n}` is a {kind} object that only exists in PyTorch here",
                              "use it directly in a call")
        if n in self.consts:
            return self.consts[n][0]
        if ctx.model and n in ctx.model.env:
            return self.lit(ctx.model.env[n])
        if n in ("True", "False"):
            return n.lower()
        if n in self.fns or n in self.models:
            return self.fns.get(n, n)
        raise Unsupported(e, f"`{n}` is not defined in this function",
                          "pass it as a parameter (Aleron functions do not read variables of other functions)")

    def attribute(self, ctx: Ctx, e: ast.Attribute) -> str:
        v = e.value
        if isinstance(v, ast.Name) and v.id == "self" and ctx.model:
            m = ctx.model
            if ("self." + e.attr) in m.env:
                return self.lit(m.env["self." + e.attr])
            for fname, _, _ in m.fields:
                if fname == self.field_name(e.attr):
                    return f"self.{fname}"
            if e.attr in m.acts or e.attr in m.seqs or e.attr in m.losses:
                raise Unsupported(e, f"`self.{e.attr}` used without calling it")
            if e.attr in m.lists:
                raise Unsupported(e, f"`self.{e.attr}` (a ModuleList) used other than in `for b in self.{e.attr}` or self.{e.attr}[i]")
            raise Unsupported(e, f"`self.{e.attr}` is not a layer, model or constant of {m.name}")
        cv = self.const_value(e, self.env(ctx))
        if cv is not None:
            return self.lit(cv)
        if e.attr == "T":
            return f"transpose({self.ex(ctx, v)}, 0, 1)"
        if e.attr in ("values",) and isinstance(v, ast.Call):
            return self.ex(ctx, v)
        if e.attr == "shape":
            raise Unsupported(e, "x.shape as a value", "use x.shape[k] (or B, T, C = x.shape)")
        if isinstance(v, ast.Name) and v.id in ctx.names:
            return f"{ctx.names[v.id]}.{e.attr}"
        d = dotted(e)
        if d and d.split(".")[0] in MODULE_ROOTS:
            if e.attr in ("float32", "float", "long", "int64"):
                return {"float32": "f32", "float": "f32", "long": "i64", "int64": "i64"}[e.attr]
            raise Unsupported(e, f"`{d}` has no Aleron equivalent")
        return f"{self.ex(ctx, v)}.{e.attr}"

    def binop(self, ctx: Ctx, e: ast.BinOp) -> str:
        cv = self.const_value(e, self.env(ctx))
        if cv is not None and not self.uses_consts(e):
            return self.lit(cv)
        op = type(e.op)
        if op is ast.Mod and isinstance(e.left, ast.Constant) and isinstance(e.left.value, str):
            return self.fstring(ctx, self.percent_format(e))
        if op is ast.Div and isinstance(e.right, ast.Constant) and isinstance(e.right.value, str):
            return self.kstr(e.right.value)       # Path(HERE) / "train.csv"
        if op is ast.Pow:
            p = self.const_value(e.right, self.env(ctx))
            base = self.atom(ctx, e.left)
            if p == 2:
                return f"{base} * {base}"
            if p == 0.5:
                return f"sqrt({base})"
            if p == -0.5:
                return f"1.0 / sqrt({base})"
            if p == 1:
                return base
            raise Unsupported(e, "** with an exponent other than 2 or 0.5", "write x * x, or use torch.sqrt")
        sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "/", ast.MatMult: "@",
               ast.Mod: "%"}.get(op)
        if sym is None:
            raise Unsupported(e, f"the operator {type(e.op).__name__}")
        left, right = self.atom(ctx, e.left), self.atom(ctx, e.right)
        if op is ast.Div:
            # Python `/` is always float division: an int literal or count on either side is a Float in Aleron
            right = self.as_float(e.right, right, ctx)
            left = self.as_float(e.left, left, ctx)
        elif op in (ast.Add, ast.Sub, ast.Mult) and self.is_int(ctx, e.left) != self.is_int(ctx, e.right):
            # Python mixes int and float freely (lr * h): the int side becomes a Float
            if self.is_int(ctx, e.left) and not isinstance(e.left, ast.Constant) and self.floaty(ctx, e.right):
                left = f"float({left})"
            elif self.is_int(ctx, e.right) and not isinstance(e.right, ast.Constant) and self.floaty(ctx, e.left):
                right = f"float({right})"
        return f"{left} {sym} {right}"

    def uses_consts(self, e) -> bool:
        return any(isinstance(n, ast.Name) and n.id in self.consts for n in trees.walk(e))

    def permutation(self, ctx: Ctx, a) -> str:
        """rng.permutation(n) -> randperm; rng.permutation(array) -> the array's items shuffled."""
        if any(isinstance(c, ast.Call) and lib_name(c.func) == "arange" for c in trees.walk(a)) or (
                isinstance(a, ast.Name) and a.id in ctx.arrays):
            x = self.atom(ctx, a)
            return f"take({x}, randperm(rows({x}), seed={self.seed(ctx)}))"
        return f"randperm({self.ex(ctx, a)}, seed={self.seed(ctx)})"

    @staticmethod
    def int_literal(node) -> bool:
        return isinstance(node, ast.Constant) and type(node.value) is int

    def scalar_index(self, ctx: Ctx, e) -> bool:
        """curve[e] of a history / 1-D vector with one index: a number."""
        if (isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id in ctx.grids
                and isinstance(e.slice, ast.Tuple) and len(e.slice.elts) == len(ctx.grids[e.value.id])
                and not any(isinstance(i, ast.Slice) for i in e.slice.elts)):
            return True
        return (isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name)
                and (e.value.id in ctx.histlists or e.value.id in ctx.vectors)
                and not isinstance(e.slice, (ast.Slice, ast.Tuple)) and not self.is_mask(ctx, e.slice))

    def vector_list(self, ctx: Ctx, e):
        """Lists of numbers written as Python lists, as the same tensor arithmetic:
        [0.0] * 40 -> np.zeros(40) + 0.0;  [t + c for t, c in zip(total, curve)] -> total + curve;
        [v / 5 for v in curve] -> curve / 5.  None when `e` is not one of these."""
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            for lst, n in ((e.left, e.right), (e.right, e.left)):
                if isinstance(lst, ast.List) and len(lst.elts) == 1 and isinstance(lst.elts[0], ast.Constant) \
                        and type(lst.elts[0].value) in (int, float) and not (
                            isinstance(n, ast.Constant) and not isinstance(n.value, int)):     # Python needs an int count
                    z = ast.Call(ast.Attribute(ast.Name("np", ast.Load()), "zeros", ast.Load()), [n], [])
                    c = lst.elts[0].value
                    out = z if c == 0 else ast.BinOp(z, ast.Add(), ast.Constant(c))
                    return ast.fix_missing_locations(ast.copy_location(out, e))
            return None
        if not (isinstance(e, ast.ListComp) and len(e.generators) == 1 and not e.generators[0].ifs):
            return None
        g = e.generators[0]
        if isinstance(g.target, ast.Tuple) and isinstance(g.iter, ast.Call) and isinstance(g.iter.func, ast.Name) \
                and g.iter.func.id == "zip" and len(g.iter.args) == len(g.target.elts) \
                and all(isinstance(t, ast.Name) for t in g.target.elts):
            subst = {t.id: a for t, a in zip(g.target.elts, g.iter.args)}
        elif isinstance(g.target, ast.Name) and (self.is_vector(ctx, g.iter) or isinstance(g.iter, ast.Name)
                                                  and g.iter.id in ctx.vectors):
            subst = {g.target.id: g.iter}
        else:
            return None
        if not all(isinstance(a, ast.Name) or self.is_vector(ctx, a) for a in subst.values()):
            return None
        if not all(isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.operator, ast.unaryop))
                   for n in trees.walk(e.elt)):
            return None
        if not any(isinstance(n, ast.Name) and n.id in subst for n in trees.walk(e.elt)):
            return None

        class _Sub(ast.NodeTransformer):
            def visit_Name(self, n):
                return copy.deepcopy(subst[n.id]) if n.id in subst else n
        return ast.fix_missing_locations(_Sub().visit(copy.deepcopy(e.elt)))

    def is_vector(self, ctx: Ctx, v) -> bool:
        """torch.zeros(40) / np.zeros(40) / x.tolist() / arithmetic of such vectors and numbers."""
        if isinstance(v, (ast.BinOp, ast.ListComp)) and self.vector_list(ctx, v) is not None:
            return True
        if isinstance(v, ast.Call) and lib_name(v.func) in ("zeros", "ones") and len(v.args) == 1 \
                and not isinstance(v.args[0], (ast.Tuple, ast.List)) and not v.keywords:
            return True
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "tolist":
            return self.is_vector(ctx, v.func.value) or isinstance(v.func.value, (ast.BinOp, ast.Name))
        if isinstance(v, ast.Name):
            return v.id in ctx.vectors or v.id in ctx.histlists
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in self.fn_vec:
            return True
        if isinstance(v, ast.Call) and lib_name(v.func) in ("array", "tensor", "asarray", "as_tensor", "from_numpy", "ascontiguousarray")                 and len(v.args) == 1:
            return self.is_vector(ctx, v.args[0])
        if isinstance(v, ast.BinOp):
            sides = [v.left, v.right]
            return any(self.is_vector(ctx, x) for x in sides) and all(
                self.is_vector(ctx, x) or isinstance(x, ast.Constant) or self.floaty(ctx, x) or self.is_int(ctx, x)
                for x in sides)
        return False

    def is_numpy(self, ctx: Ctx, node) -> bool:
        """Does this expression hold a numpy array (not a torch tensor)? From where its names were made."""
        for n in trees.walk(node):
            if isinstance(n, ast.Name) and n.id in ctx.np_names:
                return True
            if isinstance(n, ast.Call) and (dotted(n.func) or "").split(".")[0] in ("np", "numpy"):
                return True
        return False

    def unbiased_std(self, ctx: Ctx, e: ast.Call, x, numpy: bool | None) -> bool:
        """torch's std divides by N-1 unless unbiased=False / correction=0; numpy's by N unless ddof=1.
        Aleron's std divides by N."""
        for k in e.keywords:
            v = self.const_value(k.value)
            if k.arg == "unbiased":
                return bool(v)
            if k.arg == "correction":
                return v != 0
            if k.arg == "ddof":
                return v == 1
        if numpy is None:
            numpy = any(k.arg == "axis" for k in e.keywords) or self.is_numpy(ctx, x)
        return not numpy

    def sample_std(self, ctx: Ctx, out: str, x: str, dim, e) -> str:
        """Aleron's std divides by N (numpy); PyTorch's default divides by N-1: std(x, dim=k, sample=true)."""
        return out[:-1] + ", sample=true)"

    def const_axes(self, node) -> list | None:
        """(0, 2, 1) / [0, 2, 1] of constant ints -> the list; else None."""
        if not isinstance(node, (ast.Tuple, ast.List)) or not node.elts:
            return None
        vals = [self.const_value(x) for x in node.elts]
        if any(not isinstance(v, int) for v in vals) or sorted(vals) != list(range(len(vals))):
            return None
        return vals

    def is_mask(self, ctx: Ctx, node) -> bool:
        return isinstance(node, ast.Compare) and len(node.ops) == 1 or isinstance(node, ast.Name) and node.id in ctx.masks

    def np_total(self, ctx: Ctx, n) -> bool:
        """X.max() / X.sum() / X.mean() / X.min() of a numpy array, over all items: a Python number."""
        return (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and not n.args and not n.keywords
                and n.func.attr in ("max", "min", "sum", "mean") and self.is_numpy(ctx, n.func.value))

    def returns_numpy(self, fname: str) -> set:
        """The positions of the values the program's function `fname` returns that are numpy arrays (every
        `return a, b` agrees): X, y = load(p) with X = data[:, :64], data = np.array(rows)."""
        fn = next((f for f in self.tree.body if isinstance(f, ast.FunctionDef) and f.name == fname), None)
        if fn is None:
            return set()

        def np_expr(v, known):
            if isinstance(v, ast.Call) and ((dotted(v.func) or "").split(".")[0] == "torch" or (
                    isinstance(v.func, ast.Attribute) and v.func.attr in ("float", "long", "to", "cuda", "item", "tolist"))):
                return False
            return any(isinstance(n, ast.Call) and (dotted(n.func) or "").split(".")[0] in ("np", "numpy")
                       or isinstance(n, ast.Name) and n.id in known for n in trees.walk(v))
        known: set = set()
        assigns = [n for n in trees.walk(fn) if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name)]
        for _ in range(4):
            for n in assigns:
                if np_expr(n.value, known):
                    known.add(n.targets[0].id)
        for n in assigns:          # a name also bound to something else: not sure
            if n.targets[0].id in known and not np_expr(n.value, known):
                known.discard(n.targets[0].id)
        out = None
        for r in trees.walk(fn):
            if not isinstance(r, ast.Return) or r.value is None:
                continue
            items = r.value.elts if isinstance(r.value, ast.Tuple) else [r.value]
            pos = {i for i, x in enumerate(items) if np_expr(x, known)}     # data[:, :16] of a numpy data
            out = pos if out is None else out & pos
        return out or set()

    def returns(self, fname: str):
        """int / float when every `return` of the program's function `fname` gives a Python number of that kind:
        int(...), float(...), x.item() (float), a literal; None otherwise."""
        fn = next((f for f in self.tree.body if isinstance(f, ast.FunctionDef) and f.name == fname), None)
        if fn is None:
            return None
        kinds = set()
        for r in trees.walk(fn):
            if not isinstance(r, ast.Return):
                continue
            v = r.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in ("int", "float", "len"):
                kinds.add(float if v.func.id == "float" else int)
            elif isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "item" and not v.args:
                inner = v.func.value
                kinds.add(int if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                          and inner.func.attr == "sum" and isinstance(inner.func.value, ast.Compare) else float)
            elif isinstance(v, ast.Constant) and type(v.value) in (int, float):
                kinds.add(type(v.value))
            else:
                return None
        return kinds.pop() if len(kinds) == 1 else None

    def is_int(self, ctx: Ctx, node) -> bool:
        """A Python int value (Aleron Int): Python `/` on it is float division."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, int) and not isinstance(node.value, bool)
        if isinstance(node, ast.Name):
            return node.id in ctx.ints or node.id in self.consts and isinstance(self.consts[node.id][1], int)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("len", "int"):
            return True
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape" \
                and isinstance(node.slice, ast.Constant):
            return True              # VAL_FRAC * x.shape[0]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "size" \
                and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and self.returns(node.func.id) is int:
            return True              # correct_count(model, x, y) with `return int(...)`
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min") \
                and len(node.args) == 2 and not node.keywords:
            return all(self.is_int(ctx, a) for a in node.args)      # max(nb, 1)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "item":
            inner = node.func.value      # (pred == y).sum().item()
            return (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) and inner.func.attr == "sum"
                    and not inner.args and isinstance(inner.func.value, ast.Compare))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
            return self.is_int(ctx, node.left) and self.is_int(ctx, node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant)                 and type(node.right.value) is int and node.right.value >= 0:
            return self.is_int(ctx, node.left)       # (e - 1) ** 2
        return False

    def floaty(self, ctx: Ctx, node) -> bool:
        """A Python float scalar (not a tensor): a float literal, a float(...) / .item() / a Python float name."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, float)
        if isinstance(node, ast.Name):
            return node.id in ctx.floats or node.id in self.consts and isinstance(self.consts[node.id][1], float)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "item":
            return not self.is_int(ctx, node)
        if isinstance(node, ast.BinOp):
            return self.floaty(ctx, node.left) or self.floaty(ctx, node.right)
        return False

    def as_float(self, node, s: str, ctx: Ctx | None = None) -> str:
        if ctx is not None and not isinstance(node, ast.Constant) and self.is_int(ctx, node):
            return f"float({s})"
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return fmt_float(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
            return f"float({s})"
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            return f"float({s})"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "size":
            return f"float({s})"
        if isinstance(node, ast.Name) and node.id in self.consts and isinstance(self.consts[node.id][1], int):
            return f"float({s})"
        return s

    def subscript(self, ctx: Ctx, e: ast.Subscript) -> str:
        v = e.value
        lst = None
        if isinstance(v, ast.Name) and ctx.aliases.get(v.id, ("",))[0] == "list":
            lst = ctx.aliases[v.id][1]
        elif isinstance(v, ast.Name) and v.id not in ctx.names and v.id in self.const_lists:
            lst = self.const_lists[v.id]
        if lst is not None and not isinstance(e.slice, ast.Slice):
            items = [self.ex(ctx, x) for x in lst.elts]
            k = self.const_value(e.slice)
            if isinstance(k, int) and -len(items) <= k < len(items):
                return items[k]
            i = self.atom(ctx, e.slice)
            out = items[-1]
            for j in range(len(items) - 2, -1, -1):
                out = f"if {i} == {j} {{ {items[j]} }} else {{ {out} }}"
            return f"({out})" if len(items) > 1 else out
        if isinstance(v, ast.Name) and v.id in ctx.vlists:      # a Aleron List: xs[i], xs[a:], xs[a:b]
            k = self.ex(ctx, v)
            if isinstance(e.slice, ast.Slice):
                if e.slice.step is not None:
                    raise Unsupported(e, "a list slice with a step")
                lo = self.ex(ctx, e.slice.lower) if e.slice.lower is not None else "0"
                hi = self.ex(ctx, e.slice.upper) if e.slice.upper is not None else ""
                return f"{k}[{lo}:{hi}]"
            return f"{k}[{self.ex(ctx, e.slice)}]"
        if self.is_mask(ctx, e.slice):          # x[folds != k]: the rows where the mask holds
            return f"select({self.ex(ctx, v)}, {self.ex(ctx, e.slice)})"
        if self.scalar_index(ctx, e):     # history[k] -> a number
            idx = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]
            obj = self.ex(ctx, v)
            return f"item({obj}[{', '.join(self.index_bound(ctx, i, obj, d) for d, i in enumerate(idx))}])"
        # x.shape[k]
        if isinstance(v, ast.Attribute) and v.attr == "shape":
            k = self.const_value(e.slice)
            if k is None:
                raise Unsupported(e, "x.shape[k] with k not a constant")
            obj = self.ex(ctx, v.value)
            return f"rows({obj})" if k == 0 else f"size({obj}, {int(k)})"
        # self.blocks[i]
        if (isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "self" and ctx.model
                and v.attr in ctx.model.lists):
            k = self.const_value(e.slice, self.env(ctx))
            if k is None:
                raise Unsupported(e, "a ModuleList indexed with a value not known before running")
            return f"self.{ctx.model.lists[v.attr][int(k)]}"
        parts = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]
        if (len(parts) > 1 and not isinstance(parts[0], (ast.Slice, ast.Constant)) and not self.is_int(ctx, parts[0])
                and all(isinstance(q, ast.Slice) or self.is_int(ctx, q) for q in parts[1:])):
            # d[rows, 0:10] with an index tensor: take the rows, then slice the rest
            inner = ast.copy_location(ast.Subscript(v, parts[0], ast.Load()), e)
            rest = ast.Tuple([ast.Slice(None, None, None)] + list(parts[1:]), ast.Load())
            return self.subscript(ctx, ast.copy_location(ast.Subscript(inner, rest, ast.Load()), e))
        obj = self.ex(ctx, v)
        out = []
        for i, p in enumerate(parts):
            if isinstance(p, ast.Slice):
                if p.step is not None:
                    raise Unsupported(p, "a slice with a step", "slice without a step")
                lo = self.index_bound(ctx, p.lower, obj, i) if p.lower is not None else ""
                hi = self.index_bound(ctx, p.upper, obj, i) if p.upper is not None else ""
                out.append(f"{lo}:{hi}" if (lo or hi) else ":")
            elif isinstance(p, ast.Constant) and p.value is None:
                raise Unsupported(p, "x[:, None] (a new axis)", "x.unsqueeze(1)")
            elif isinstance(p, ast.Constant) and p.value is Ellipsis:
                raise Unsupported(p, "... in an index", "write `:` for each leading dim")
            else:
                out.append(self.index_bound(ctx, p, obj, i))
        return f"{obj}[{', '.join(out)}]"

    def index_bound(self, ctx: Ctx, e, obj: str, dim: int) -> str:
        cv = self.const_value(e, self.env(ctx))
        if cv is not None and cv < 0:
            return f"{'rows(' + obj + ')' if dim == 0 else f'size({obj}, {dim})'} - {int(-cv)}"
        return self.ex(ctx, e)

    # ---- calls
    def call(self, ctx: Ctx, e: ast.Call) -> str:
        f = e.func
        if ctx.histlists:
            r = self.hist_read(ctx, e)
            if r is not None:
                return r
        if isinstance(f, ast.Name):
            return self.call_name(ctx, e, f.id)
        if isinstance(f, ast.Attribute):
            d = dotted(f)
            root = d.split(".")[0] if d else None
            if d == "os.path.join" and not (isinstance(f.value, ast.Name) and f.value.id in ctx.names):
                return self.path_str(ctx, e)
            if root in MODULE_ROOTS and not (isinstance(f.value, ast.Name) and f.value.id in ctx.names):
                return self.call_lib(ctx, e, d)
            # self.<layer/model/method/act/seq>(...)
            if isinstance(f.value, ast.Name) and f.value.id == "self" and ctx.model:
                m = ctx.model
                a = f.attr
                if a in m.acts:
                    fn = m.acts[a]
                    x = self.ex(ctx, e.args[0])
                    return x if fn is None else f"{fn}({x})"
                if a in m.losses:
                    return f"{m.losses[a]}({', '.join(self.ex(ctx, x) for x in e.args)})"
                if a in m.seqs:
                    x = self.ex(ctx, e.args[0])
                    for kind, n in m.seqs[a]:
                        x = f"self.{n}({x})" if kind == "field" else (x if n is None else f"{n}({x})")
                    return x
            # self.blocks[i](x)
            return self.call_method(ctx, e)
        if isinstance(f, ast.Subscript):
            parts = self.seq_part(ctx, f)
            if parts is not None and len(e.args) == 1:
                return self.seq_apply(ctx, f, parts, self.ex(ctx, e.args[0]))
            target = self.ex(ctx, f)
            return f"{target}({', '.join(self.ex(ctx, x) for x in e.args)})"
        raise Unsupported(e, "a call of a computed function")

    def args(self, ctx: Ctx, e: ast.Call) -> list:
        return [self.ex(ctx, a) for a in e.args]

    def call_name(self, ctx: Ctx, e: ast.Call, n: str) -> str:
        if n in ctx.aliases:
            kind, v = ctx.aliases[n]
            if kind == "loss":
                return f"{v}({', '.join(self.args(ctx, e))})"
            if kind == "act":
                x = self.ex(ctx, e.args[0])
                return x if v is None else f"{v}({x})"
            if kind == "lambda":
                return self.inline_lambda(ctx, v, e)
            if kind == "parts" and len(e.args) == 1:
                return self.seq_apply(ctx, v[0], v[1], self.ex(ctx, e.args[0]))
            if kind == "field":
                return f"{v}({', '.join(self.args(ctx, e))})"
        if n in ctx.names:            # a model held in a variable: model(x)
            return f"{ctx.names[n]}({', '.join(self.args(ctx, e))})"
        if n in ("sum", "len") and len(e.args) == 1 and isinstance(e.args[0], ast.Name) and e.args[0].id in ctx.runlists:
            return self.running_read(ctx, n, e.args[0].id)
        if n in ("len", "max", "min", "sum") and len(e.args) == 1 and not e.keywords \
                and isinstance(e.args[0], ast.Name) and e.args[0].id in ctx.vlists:
            return f"{n}({self.ex(ctx, e.args[0])})"          # of a Aleron List
        if n == "len":
            return f"rows({self.ex(ctx, e.args[0])})"
        if n in ("float", "int", "str"):
            if len(e.args) != 1:
                raise Unsupported(e, f"{n}() with {len(e.args)} arguments")
            a = e.args[0]
            if n == "float" and isinstance(a, ast.Call) and len(a.args) == 1 and isinstance(a.args[0], ast.Name) \
                    and a.args[0].id in ctx.runlists and (lib_name(a.func) in ("mean", "fmean", "sum")
                                                          or isinstance(a.func, ast.Name) and a.func.id == "sum"):
                return self.ex(ctx, a)          # float(np.mean(losses)) of a running sum: a number already
            if n == "float" and isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) and (
                    a.func.attr in ("item", "mean", "sum") or self.np_total(ctx, a)):
                inner = self.ex(ctx, a)
                s = a.func.value if a.func.attr == "item" else a
                count = isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute) and s.func.attr == "sum" and (
                    isinstance(s.func.value, ast.Compare) or lib_name(s.func) and len(s.args) == 1
                    and isinstance(s.args[0], ast.Compare))
                if count:                                # float(np.sum(pred == y)): a count is an Int
                    return f"float({inner})" if a.func.attr == "item" else f"float(item({inner}))"
                if self.np_total(ctx, a):
                    return f"float(item({inner}))"    # an int array's max is an Int
                return inner if a.func.attr == "item" or inner.startswith("accuracy(") else f"item({inner})"
            if n == "int" and isinstance(a, ast.Call) and isinstance(a.func, ast.Attribute) \
                    and a.func.attr in ("sum", "argmax", "max", "min") and not a.keywords \
                    and (lib_name(a.func) is None and not a.args or lib_name(a.func) is not None and len(a.args) == 1):
                return f"int(item({self.ex(ctx, a)}))"      # int(y.sum()), int(np.argmax(means)): a 0-d tensor
            return f"{n}({self.ex(ctx, a)})"
        if n == "print":
            raise Unsupported(e, "print() inside an expression")
        if n == "round" and len(e.args) == 2:
            return self.ex(ctx, e.args[0])        # round(x, 4) for printing: Aleron prints 6 significant digits
        if n == "round" and len(e.args) == 1 and not e.keywords:
            return f"round({self.ex(ctx, e.args[0])})"    # halves to even, as in Python
        if n in ("max", "min", "abs", "sum") and len(e.args) >= 1:
            if n == "abs" and len(e.args) == 1:
                return f"abs({self.ex(ctx, e.args[0])})"
            if n in ("max", "min") and len(e.args) == 2 and not e.keywords and all(
                    not any(isinstance(c, ast.Call) and not (isinstance(c.func, ast.Name) and c.func.id in (
                        "len", "int", "float")) for c in trees.walk(a)) for a in e.args):
                # max(nb, 1) of two numbers: the first of the larger (smaller) one, as Python picks
                a, b = e.args
                fa, fb = self.floaty(ctx, a), self.floaty(ctx, b)
                xa, xb = self.atom(ctx, a), self.atom(ctx, b)
                if fa and self.int_literal(b):
                    xb += ".0"
                elif fb and self.int_literal(a):
                    xa += ".0"
                return f"if {xa} {'>=' if n == 'max' else '<='} {xb} {{ {xa} }} else {{ {xb} }}"
            raise Unsupported(e, f"Python's {n}() on numbers", "use an if: best = acc if acc > best else best")
        if n in ("range", "enumerate", "zip", "list", "dict", "sorted", "open", "isinstance", "getattr", "setattr"):
            raise Unsupported(e, f"{n}() (no Aleron equivalent here)",
                              "loop over range(n), and read files with np.loadtxt(path, delimiter=\",\", skiprows=1)")
        if n in self.models:
            self.site += 1
            return f"{n}(seed={self.site - 1})"
        if n in self.fns:
            free = [self.name(ctx, ast.copy_location(ast.Name(x, ast.Load()), e)) for x in self.free.get(n, [])]
            skip = self.param_alias.get(n, {})
            names = {v[0] for v in skip.values()}
            d = next((x for x in self.tree.body if isinstance(x, ast.FunctionDef) and x.name == n), None)
            if d is not None and not any(k.arg is None for k in e.keywords) and not any(
                    isinstance(a, ast.Starred) for a in e.args):
                # every parameter in order: given by position, by keyword, or its default value
                params = [a.arg for a in d.args.args]
                dflt = dict(zip(params[len(params) - len(d.args.defaults):], d.args.defaults))
                given = {k.arg: k.value for k in e.keywords}
                pos = []
                for i, p in enumerate(params):
                    if i in skip:
                        continue
                    v = e.args[i] if i < len(e.args) else given.get(p, dflt.get(p))
                    if v is None:
                        raise Unsupported(e, f"`{n}()` is called without its parameter `{p}`")
                    pos.append(self.ex(ctx, v))
                kws = []
            else:
                pos = [self.ex(ctx, a) for i, a in enumerate(e.args) if i not in skip]
                kws = [f'{k.arg}={self.ex(ctx, k.value)}' for k in e.keywords if k.arg not in names]
            call = f"{self.fns[n]}({', '.join(pos + free + kws)})"
            if n in self.fallible:
                if not (ctx.fallible or self.is_main_ctx(ctx)):
                    raise Unsupported(e, f"`{n}` reads a file, so only main() or another file-reading function may call it",
                                      "call it from main() and pass the data on")
                return call + "?"
            return call
        raise Unsupported(e, f"`{n}()` is not defined", "define it in this file")

    def is_main_ctx(self, ctx: Ctx) -> bool:
        return ctx.model is None and not ctx.fallible

    def inline_lambda(self, ctx: Ctx, lam: ast.Lambda, e: ast.Call) -> str:
        params = [a.arg for a in lam.args.args]
        if len(params) != len(e.args):
            raise Unsupported(e, "lambda called with the wrong number of arguments")
        vals = [self.ex(ctx, a) for a in e.args]
        saved = dict(ctx.names)
        for p, v in zip(params, vals):
            ctx.names[p] = v if re.fullmatch(r"[\w.]+", v) else f"({v})"
        try:
            return self.ex(ctx, lam.body)
        finally:
            ctx.names = saved

    def dim_kw(self, ctx: Ctx, e: ast.Call, pos: int) -> str | None:
        d = kw(e, "dim", pos)
        if d is None:
            d = kw(e, "axis")
        return self.ex(ctx, d) if d is not None else None

    def clamp(self, ctx: Ctx, x_node, lo, hi) -> str:
        """max(x, lo) / min(x, hi) as exact arithmetic with a mask: x + (x < lo) * (lo - x)."""
        out = self.atom(ctx, x_node)
        for bound, op in ((lo, "<"), (hi, ">")):
            if bound is None:
                continue
            b = self.atom(ctx, bound)
            if isinstance(bound, ast.Constant) and isinstance(bound.value, int):
                b = self.lit(float(bound.value))
            t = self.fresh(ctx, "c")
            ctx.pre.append(f"let {t} = {out}")
            out = f"({t} + cast({t} {op} {b}, f32) * ({b} - {t}))"
        return out

    def call_lib(self, ctx: Ctx, e: ast.Call, d: str) -> str:
        n = d.split(".")[-1]
        a = e.args
        if n in ("clamp", "clip") and a:            # torch.clamp(x, min=a, max=b) / np.clip(x, a, b)
            lo = a[1] if len(a) > 1 else kw(e, "min") or kw(e, "a_min")
            hi = a[2] if len(a) > 2 else kw(e, "max") or kw(e, "a_max")
            return self.clamp(ctx, a[0], lo, hi)
        if n == "max_pool2d" and ctx.model is not None and len(a) >= 2 and not e.keywords:
            k = self.const_value(a[1], self.env(ctx))
            if k is not None and len(a) == 2:
                return f"self.pool{int(k)}_({self.ex(ctx, a[0])})"
        if n == "where" and len(a) == 3:
            # torch.where(c, a, b) = b + c * (a - b) (c is 0/1)
            def side(x):
                f = lib_name(x.func) if isinstance(x, ast.Call) else None
                if f in ("ones_like", "zeros_like"):
                    return "1.0" if f == "ones_like" else "0.0"
                return self.atom(ctx, x)
            yes, no = side(a[1]), side(a[2])
            return f"{no} + cast({self.ex(ctx, a[0])}, f32) * ({yes} - {no})"
        if n in ("mean", "fmean", "sum") and len(a) == 1 and isinstance(a[0], ast.Name) and a[0].id in ctx.runlists:
            return self.running_read(ctx, "mean" if n != "sum" else "sum", a[0].id)
        cv = self.const_value(e, self.env(ctx))
        if cv is not None:
            return self.lit(cv)
        if n in ("loadtxt", "genfromtxt"):
            return self.loadtxt(ctx, e)
        if d.endswith("path.join"):
            return self.path_str(ctx, e)
        if n in ("Sequential",) or n in LAYERS:
            return self.bare_model(ctx, e, n)
        if n in ("tensor", "from_numpy", "as_tensor", "asarray", "array", "ascontiguousarray"):
            x = self.ex(ctx, a[0])
            dt = kw(e, "dtype")
            if dt is not None:
                t = dotted(dt) or ""
                if t.endswith(("long", "int64")):
                    return f"cast({x}, i64)"
                if t.endswith(("float32", "float")) and x.startswith("cast("):
                    return f"cast({x}, f32)"
            return x
        if n in ELEMENTWISE and len(a) == 1:
            return f"{n}({self.ex(ctx, a[0])})"
        if n in ("softmax", "log_softmax"):
            dim = self.dim_kw(ctx, e, 1) or "-1"
            return f"{n}({self.ex(ctx, a[0])}, dim={dim})"
        if n in REDUCE:
            dim = self.dim_kw(ctx, e, 1)
            x = self.ex(ctx, a[0])
            if n in ("sum", "mean") and isinstance(a[0], ast.Compare):   # np.sum(pred == y): a count
                x = f"cast({x}, {'i64' if n == 'sum' else 'f32'})"
            if n == "argmax" and dim is None:     # over all items
                return f"argmax(reshape({x}, [-1]), dim=0)"
            out = f"{n}({x}, dim={dim})" if dim is not None else f"{n}({x})"
            if n == "std" and self.unbiased_std(ctx, e, a[0], numpy=d.split(".")[0] in ("np", "numpy")):
                out = self.sample_std(ctx, out, x, dim, e)
            return out
        if n in ("cat", "concat", "concatenate"):
            items = self.list_arg(ctx, a[0])
            return f"concat([{', '.join(items)}], dim={self.dim_kw(ctx, e, 1) or '0'})"
        if n == "stack":
            dim = self.dim_kw(ctx, e, 1) or "0"
            items = self.list_arg(ctx, a[0])
            return f"concat([{', '.join(f'unsqueeze({x}, {dim})' for x in items)}], dim={dim})"
        if n == "matmul":
            return f"{self.atom(ctx, a[0])} @ {self.atom(ctx, a[1])}"
        if n == "transpose":
            if len(a) == 3 and not e.keywords:          # torch.transpose(x, a, b): swap two axes
                return f"transpose({self.ex(ctx, a[0])}, {self.ex(ctx, a[1])}, {self.ex(ctx, a[2])})"
            axes = a[1] if len(a) == 2 else kw(e, "axes")    # np.transpose(x, (0, 2, 1)): a permutation
            perm = self.const_axes(axes)
            if perm is None:
                raise Unsupported(e, "np.transpose without constant axes", "np.transpose(x, (0, 2, 1)) or x.permute(0, 2, 1)")
            return self.permute(self.ex(ctx, a[0]), perm)
        if n in ("reshape", "view"):
            return self.reshape(ctx, self.ex(ctx, a[0]), a[1:], e)
        if n == "flatten":
            return self.flatten(ctx, self.ex(ctx, a[0]), e, 1)
        if n == "unsqueeze":
            return f"unsqueeze({self.ex(ctx, a[0])}, {self.ex(ctx, a[1])})"
        if n == "permutation" and a:
            return self.permutation(ctx, a[0])
        if n == "arange" and 1 <= len(a) <= 2 and not e.keywords:
            if len(a) == 1:
                return f"arange({self.ex(ctx, a[0])})"
            lo = self.ex(ctx, a[0])
            return f"(arange({self.atom(ctx, a[1])} - {self.atom(ctx, a[0])}) + {lo})"
        if n == "randperm":
            return f"randperm({self.ex(ctx, a[0])}, seed={self.seed(ctx)})"
        if n in ("randn", "rand"):
            if n == "rand":
                raise Unsupported(e, "torch.rand (uniform)", "torch.randn")
            return f"randn([{', '.join(self.dims(ctx, a))}], seed={self.seed(ctx)})"
        if n == "randint":
            lo, hi, size = (a[0], a[1], a[2]) if len(a) >= 3 else (ast.Constant(0), a[0], a[1])
            return f"randint([{', '.join(self.dims(ctx, [size]))}], {self.ex(ctx, lo)}, {self.ex(ctx, hi)}, seed={self.seed(ctx)})"
        if n in ("zeros", "ones"):
            return f"{n}([{', '.join(self.dims(ctx, a))}])"
        if n == "cross_entropy":
            return f"cross_entropy({self.ex(ctx, a[0])}, {self.ex(ctx, a[1])})"
        if n == "mse_loss":
            return f"mse({self.ex(ctx, a[0])}, {self.ex(ctx, a[1])})"
        if n == "deepcopy":
            x = a[0]
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "state_dict":
                x = x.func.value
            return f"copy({self.ex(ctx, x)})"
        if n in ("Adam", "SGD", "AdamW"):
            if n == "AdamW":
                raise Unsupported(e, "AdamW", "torch.optim.Adam")
            extra = [k.arg for k in e.keywords if k.arg != "lr"]
            if extra:
                raise Unsupported(e, f"optimizer option `{extra[0]}`", "only lr= is supported")
            m = a[0]
            several = self.param_models(ctx, m)
            if several:
                lr = kw(e, "lr", 1)
                return f"{n.lower()}({self.compose(ctx, several, e.lineno, chain=False)}, lr={self.ex(ctx, lr) if lr is not None else '0.001'})"
            if isinstance(m, ast.Call) and isinstance(m.func, ast.Attribute) and m.func.attr == "parameters":
                m = m.func.value
            else:
                raise Unsupported(e, "an optimizer over something other than model.parameters()")
            lr = kw(e, "lr", 1)
            return f"{n.lower()}({self.ex(ctx, m)}, lr={self.ex(ctx, lr) if lr is not None else '0.001'})"
        if n in ("sqrt", "exp", "log") and d.startswith("math."):
            raise Unsupported(e, f"math.{n} of a value known only when running", f"torch.{n} of a tensor")
        if n == "where":
            raise Unsupported(e, "torch.where", "compute both sides and combine with arithmetic, or avoid the case")
        raise Unsupported(e, f"`{d}` is not supported by the checker", ALTERNATIVES.get(n, "write it with other torch operations"))

    def path_str(self, ctx: Ctx, e) -> str:
        """os.path.join(HERE, "train.csv") / Path(HERE) / "train.csv" -> "train.csv" (the working directory);
        os.path.join(HERE, name) -> name, the file name a function was given."""
        if isinstance(e, ast.Call) and dotted(e.func) == "os.path.join":
            rest = [x for x in e.args if not (isinstance(x, ast.Name) and x.id in self.path_bases)]
            if len(rest) == 1 and len(e.args) > 1 and not isinstance(rest[0], ast.Constant):
                return self.ex(ctx, rest[0])
        lits = [n.value for n in trees.walk(e) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        if not lits:
            raise Unsupported(e, "a file path that is not a literal file name", 'np.loadtxt("train.csv", ...)')
        return self.kstr(lits[-1])

    def param_models(self, ctx: Ctx, e) -> list | None:
        """list(a.parameters()) + list(b.parameters()) / itertools.chain(a.parameters(), ...) -> [a, b]."""
        if isinstance(e, ast.Name) and ctx.aliases.get(e.id, ("",))[0] == "params":
            return ctx.aliases[e.id][1]
        if (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "parameters"
                and isinstance(e.func.value, ast.Name) and ctx.aliases.get(e.func.value.id, ("",))[0] == "params"):
            return ctx.aliases[e.func.value.id][1]
        def params_of(x):
            if isinstance(x, ast.Call) and dotted(x.func) == "list" and len(x.args) == 1:
                x = x.args[0]
            if (isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "parameters"
                    and isinstance(x.func.value, ast.Name) and x.func.value.id in ctx.model_of):
                return [x.func.value.id]
            return None
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
            a, b = self.param_models(ctx, e.left) or params_of(e.left), params_of(e.right)
            return a + b if a and b else None
        if isinstance(e, ast.Call) and (dotted(e.func) or "").endswith("chain") and e.args:
            parts = [params_of(x) for x in e.args]
            return sum(parts, []) if all(parts) else None
        return None

    def seq_part(self, ctx: Ctx, e) -> list | None:
        """autoencoder[1] / autoencoder[:2] where autoencoder is a synthesized nn.Sequential -> its items."""
        if not (isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name)
                and ctx.model_of.get(e.value.id) in self.seq_parts):
            return None
        parts = self.seq_parts[ctx.model_of[e.value.id]]
        k = e.slice
        def const(x, d):
            if x is None:
                return d
            v = self.const_value(x, {})
            return int(v) if isinstance(v, (int, float)) else None
        if isinstance(k, ast.Slice) and k.step is None:
            a, b = const(k.lower, 0), const(k.upper, len(parts))
            return None if a is None or b is None else parts[a:b]
        i = const(k, None)
        return None if i is None or not -len(parts) <= i < len(parts) else [parts[i]]

    def seq_apply(self, ctx: Ctx, e, parts, x: str) -> str:
        m = self.ex(ctx, e.value)
        for kind, n in parts:
            x = f"{m}.{n}({x})" if kind == "field" else (x if n is None else f"{n}({x})")
        return x

    def compose(self, ctx: Ctx, names: list, line: int, chain: bool) -> str:
        """One model holding the given model variables as fields (what one optimizer / nn.Sequential needs in
        Aleron); the variables then name its fields, so training it trains them."""
        self.site += 1
        tname = f"Joint{self.site}"
        everything, names = names, list(dict.fromkeys(n for n in names if n in ctx.model_of))
        lines = [f"model {tname} {{"] + [f"  m{i}: {ctx.model_of[n]}" for i, n in enumerate(names)]
        parts = []
        if chain:
            x = "x"
            for n in everything:
                if n in names:
                    x = f"self.m{names.index(n)}({x})"
                    parts.append(("field", f"m{names.index(n)}"))
                else:
                    fn = ctx.aliases[n][1]
                    x = x if fn is None else f"{fn}({x})"
                    parts.append(("act", fn))
            lines.append(f"  fn forward(self, x) {{ {x} }}")
            self.seq_parts[tname] = parts
        lines.append("}")
        self.extra.append((0, "\n".join(lines), line))
        var = self.fresh(ctx, "joint")
        ctx.pre.append(f"let {var} = {tname}(seed={self.site - 1})")
        ctx.composites[var] = tname
        for i, n in enumerate(names):
            k = ctx.names.pop(n, None)
            if k:     # its own binding is now unused: the model lives in the joint model
                at = [j for j, o in enumerate(self.out) if o[1].startswith(f"let {k} = ")]
                if at and not any(re.search(rf"[^\w.]{re.escape(k)}\b", " " + o[1]) for o in self.out[at[0] + 1:]):
                    del self.out[at[0]]
            ctx.aliases[n] = ("field", f"{var}.m{i}")
            ctx.model_of.pop(n, None)
        self.notes.append(f"line {line}: {', '.join(names)} are trained together: they become parts of one model "
                          f"(their initial weights are drawn again)")
        return var

    def bare_model(self, ctx: Ctx, e: ast.Call, n: str) -> str:
        """model = nn.Sequential(...) / nn.Linear(...) outside a class: a Aleron model with a forward."""
        if n == "Sequential" and e.args and all(isinstance(x, ast.Name) and (
                x.id in ctx.model_of or ctx.aliases.get(x.id, ("",))[0] == "act") for x in e.args) and any(
                x.id in ctx.model_of for x in e.args):
            return self.compose(ctx, [x.id for x in e.args], e.lineno, chain=True)
        self.site += 1
        name = f"Net{self.site}"
        m = ModelInfo(name, None, env={})
        items = e.args if n == "Sequential" else [e]
        lines = [f"model {name} {{"]
        chain = "x"
        parts = []
        for i, it in enumerate(items):
            r = self.module_decl(m, it, it)
            if r is None or r[0] not in ("field", "act"):
                raise Unsupported(it, "only layers and activations inside nn.Sequential")
            if r[0] == "field":
                lines.append(f"  l{i}: {r[1]}")
                chain = f"self.l{i}({chain})"
                parts.append(("field", f"l{i}"))
            else:
                if r[1] is not None:
                    chain = f"{r[1]}({chain})"
                parts.append(("act", r[1]))
        lines.append(f"  fn forward(self, x) {{ {chain} }}")
        lines.append("}")
        body = "\n".join(lines[1:])
        if body in self.synth:     # the same layers again: the same model type (it can replace the first one)
            return f"{self.synth[body]}(seed={self.site - 1})"
        self.synth[body] = name
        self.seq_parts[name] = parts
        self.extra.append((0, "\n".join(lines), e.lineno))
        return f"{name}(seed={self.site - 1})"

    def list_arg(self, ctx: Ctx, e) -> list:
        if isinstance(e, (ast.List, ast.Tuple)):
            return [self.ex(ctx, x) for x in e.elts]
        if isinstance(e, ast.ListComp) and len(e.generators) == 1:
            g = e.generators[0]
            if isinstance(g.iter, (ast.List, ast.Tuple)) and isinstance(g.target, ast.Name):
                out = []
                for item in g.iter.elts:
                    saved = dict(ctx.names)
                    ctx.names[g.target.id] = self.atom(ctx, item)
                    out.append(self.ex(ctx, e.elt))
                    ctx.names = saved
                return out
        raise Unsupported(e, "torch.cat/stack of a list built at run time", "list the tensors: torch.cat([a, b, c], dim=1)")

    def dims(self, ctx: Ctx, args) -> list:
        if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
            args = args[0].elts
        return [self.ex(ctx, x) for x in args]

    def reshape(self, ctx: Ctx, x: str, args, e) -> str:
        return f"reshape({x}, [{', '.join(self.dims(ctx, args))}])"

    def flatten(self, ctx: Ctx, x: str, e: ast.Call, pos: int) -> str:
        s = kw(e, "start_dim", pos)
        sv = self.const_value(s) if s is not None else 0
        if sv == 1:
            return f"flatten({x})"
        if sv == 0:
            return f"reshape({x}, [-1])"
        raise Unsupported(e, "flatten from a dim other than 0 or 1", "x.reshape(...)")

    def call_method(self, ctx: Ctx, e: ast.Call) -> str:
        f = e.func
        m = f.attr
        obj_node = f.value
        # accuracy idioms
        acc = self.accuracy(ctx, e)
        if acc is not None:
            return acc
        if m in ("clamp", "clamp_min", "clamp_max", "clip"):
            lo = e.args[0] if e.args and m != "clamp_max" else kw(e, "min")
            hi = (e.args[0] if m == "clamp_max" and e.args else e.args[1] if m in ("clamp", "clip") and len(e.args) > 1
                  else kw(e, "max"))
            return self.clamp(ctx, obj_node, lo, hi)
        if m == "item":
            inner = self.accuracy(ctx, obj_node)
            if inner is not None:
                return inner
            if self.scalar_index(ctx, obj_node):      # curve[e].item(): curve[e] is a number already
                return self.ex(ctx, obj_node)
            return f"item({self.ex(ctx, obj_node)})"
        if m == "state_dict":
            raise Unsupported(e, "model.state_dict() kept as a value: it shares the live weights, so it changes as "
                                 "training goes on", "copy.deepcopy(model.state_dict())")
        if m == "parameters":
            raise Unsupported(e, "model.parameters() outside an optimizer")
        if m == "permutation" and (isinstance(obj_node, ast.Name) and ctx.aliases.get(obj_node.id, ("",))[0] == "gen"
                                   or isinstance(obj_node, ast.Call)
                                   and (dotted(obj_node.func) or "").split(".")[-1] in ("default_rng", "RandomState")):
            return self.permutation(ctx, e.args[0])
        obj = self.atom(ctx, obj_node)
        if m in NOOP_METHODS:
            return obj
        if m == "to":
            for a in e.args:
                t = dotted(a) or ""
                if t.endswith(("long", "int64")):
                    return f"cast({obj}, i64)"
                if t.endswith(("float32", "float")):
                    return f"cast({obj}, f32)"
            return obj
        if m == "astype":
            t = dotted(e.args[0]) if e.args else ""
            if t and t.endswith(("int64", "long", "int32", "int")):
                return f"cast({obj}, i64)"
            if t and t.endswith(("float32", "float64", "float")):
                return f"cast({obj}, f32)"        # (rows of ints read from a CSV are i64)
            return obj
        if m == "float":
            return f"cast({obj}, f32)"
        if m == "long":
            return f"cast({obj}, i64)"
        if m in ("view", "reshape"):
            return self.reshape(ctx, obj, e.args, e)
        if m == "flatten":
            return self.flatten(ctx, obj, e, 0)
        if m == "permute":
            perm = [self.const_value(a) for a in (e.args[0].elts if len(e.args) == 1 and isinstance(e.args[0], ast.Tuple) else e.args)]
            if None in perm:
                raise Unsupported(e, "permute with non-constant axes")
            return self.permute(obj, [int(p) for p in perm])
        if m == "transpose":
            if len(e.args) == 2 and not isinstance(e.args[0], (ast.Tuple, ast.List)):     # x.transpose(a, b): swap
                return f"transpose({obj}, {self.ex(ctx, e.args[0])}, {self.ex(ctx, e.args[1])})"
            # numpy's x.transpose(0, 1, 3, 2, 4) / x.transpose((1, 0)): a permutation of all the axes
            axes = e.args[0] if len(e.args) == 1 else ast.Tuple(list(e.args), ast.Load()) if e.args else None
            perm = self.const_axes(axes)
            if perm is None:
                raise Unsupported(e, "x.transpose() without the axes", "x.permute(0, 2, 1) with every axis")
            return self.permute(obj, perm)
        if m == "t":
            return f"transpose({obj}, 0, 1)"
        if m == "size":
            if not e.args:
                raise Unsupported(e, "x.size() as a value", "x.size(k) or B, T, C = x.shape")
            k = self.const_value(e.args[0])
            return f"rows({obj})" if k == 0 else f"size({obj}, {self.ex(ctx, e.args[0])})"
        if m == "unsqueeze":
            return f"unsqueeze({obj}, {self.ex(ctx, e.args[0])})"
        if m in ELEMENTWISE and not e.args:
            return f"{m}({obj})"
        if m in ("softmax", "log_softmax"):
            return f"{m}({obj}, dim={self.dim_kw(ctx, e, 0) or '-1'})"
        if m == "sum" and isinstance(obj_node, ast.Compare):
            obj = f"cast({obj}, i64)"
        if m == "mean" and isinstance(obj_node, ast.Compare):      # numpy: (pred == y).mean() of booleans
            obj = f"cast({obj}, f32)"
        if m in REDUCE:
            dim = self.dim_kw(ctx, e, 0)
            if kw(e, "keepdim") is not None:
                raise Unsupported(e, "keepdim=True", "reduce, then x.unsqueeze(dim)")
            if m == "argmax" and dim is None:
                return f"argmax(reshape({obj}, [-1]), dim=0)"
            out = f"{m}({obj}, dim={dim})" if dim is not None else f"{m}({obj})"
            if m == "std" and self.unbiased_std(ctx, e, obj_node, numpy=None):
                out = self.sample_std(ctx, out, obj, dim, e)
            return out
        if m == "sum" or m == "mean":
            return f"{m}({obj})"
        if m in ("argmax",):
            dim = self.dim_kw(ctx, e, 0)
            return f"argmax({obj}, dim={dim})" if dim is not None else f"argmax(reshape({obj}, [-1]), dim=0)"
        if m == "matmul":
            return f"{obj} @ {self.atom(ctx, e.args[0])}"
        if m in ("format", "join", "split", "strip"):
            raise Unsupported(e, f"str.{m}", "f-strings")
        # a method of a model: model.method(x) / self.method(x) / self.block(x) (a sub-model)
        args = ", ".join(self.ex(ctx, a) for a in e.args)
        return f"{obj}.{m}({args})"

    def permute(self, x: str, perm: list) -> str:
        cur = list(range(len(perm)))
        out = x
        for i in range(len(perm)):
            j = cur.index(perm[i])
            if j != i:
                out = f"transpose({out}, {i}, {j})"
                cur[i], cur[j] = cur[j], cur[i]
        return out

    def accuracy(self, ctx: Ctx, e) -> str | None:
        """(logits.argmax(1) == y).float().mean() -> accuracy(logits, y); also via pred = logits.argmax(1)."""
        if not (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "mean"):
            return None
        inner = e.func.value
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) and inner.func.attr in ("float", "double"):
            inner = inner.func.value
        if not (isinstance(inner, ast.Compare) and len(inner.ops) == 1 and isinstance(inner.ops[0], ast.Eq)):
            return None
        a, b = inner.left, inner.comparators[0]
        logits = self.argmax_of(ctx, a)
        if logits is None:
            logits, a, b = self.argmax_of(ctx, b), b, a
            if logits is None:
                return None
        return f"accuracy({logits}, {self.ex(ctx, b)})"

    def argmax_of(self, ctx: Ctx, e) -> str | None:
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "argmax":
            return self.ex(ctx, e.func.value)
        if isinstance(e, ast.Call) and lib_name(e.func) == "argmax" and e.args:
            return self.ex(ctx, e.args[0])
        if isinstance(e, ast.Name) and e.id in ctx.argmax:
            return ctx.argmax[e.id]
        return None

    def loadtxt(self, ctx: Ctx, e: ast.Call) -> str:
        path = e.args[0] if e.args else kw(e, "fname")
        delim = kw(e, "delimiter")
        if not (isinstance(delim, ast.Constant) and delim.value == ","):
            raise Unsupported(e, "np.loadtxt without delimiter=\",\"", 'np.loadtxt(path, delimiter=",", skiprows=1)')
        skip = kw(e, "skiprows")
        header = "true" if (isinstance(skip, ast.Constant) and skip.value == 1) else "false"
        if kw(e, "skip_header") is not None:
            header = "true"
        k = self.columns(e)
        if not (ctx.fallible or self.is_main_ctx(ctx)):
            raise Unsupported(e, "reading a file inside a model", "read files in main() or a function it calls")
        cols = f", cols={k}" if k is not None else ""
        out = f"read_csv({self.ex(ctx, path)}{cols}, header={header})?"
        dt = dotted(kw(e, "dtype")) or ""
        if dt.endswith(("int64", "int32", "int", "long")):
            out = f"cast({out}, i64)"
        return out

    def columns(self, e: ast.Call) -> int:
        """The column count: from the file when it can be found, else from the comment `# cols=K` on the line."""
        line = self.src.splitlines()[e.lineno - 1]
        m = re.search(r"#\s*cols\s*=\s*(\d+)", line)
        if m:
            return int(m.group(1))
        import os
        here = os.path.dirname(os.path.abspath(self.path))
        counts = set()
        for name in self.file_names(e.args[0] if e.args else kw(e, "fname")):
            for base in (here, os.getcwd()):
                p = os.path.join(base, name)
                if os.path.exists(p):
                    with open(p, encoding="utf-8") as fh:
                        counts.add(len(fh.readline().split(",")))
                    break
        if len(counts) == 1:
            return counts.pop()
        if len(counts) > 1:      # one reader for files of different widths (unlabeled.csv 20, train.csv 21)
            self.notes.append(f"line {e.lineno}: this reader is used for CSV files with {sorted(counts)} columns: "
                              "the count is read from each file when the program runs")
            return None
        k = self.columns_used(e)
        if k is not None:
            return k
        self.notes.append(f"line {e.lineno}: the column count of the CSV file is read from the file when the program "
                          "runs (a `# cols=K` comment on the line lets the checker check its uses)")
        return None


    def file_names(self, path) -> list:
        """The literal file names a path expression can be: a literal, or a parameter of the function, followed to
        the literals its callers pass."""
        if path is None:
            return []
        lits = [n.value for n in trees.walk(path) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        if lits:
            return [lits[-1]]
        if isinstance(path, ast.Name):
            fn = self.enclosing(path, ast.FunctionDef)
            if fn is not None:
                names = [a.arg for a in fn.args.args]
                if path.id in names:
                    i = names.index(path.id)
                    out = []
                    for c in trees.walk(self.tree):
                        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == fn.name:
                            a = c.args[i] if len(c.args) > i else kw(c, path.id)
                            out += self.file_names(a)
                    return out
            for st in trees.walk(self.tree):     # NAME = "train.csv"
                if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == path.id for t in st.targets):
                    return self.file_names(st.value)
        return []

    def columns_used(self, e) -> int | None:
        """Without the file: the largest constant column index read from the loaded array, + 1 (only when no
        negative index is used)."""
        st = self.parents.get(id(e))
        if not (isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name)):
            return None
        name = st.targets[0].id
        scope = self.enclosing(e, ast.FunctionDef) or self.tree
        names = {name}

        def base(v):      # torch.tensor(a, ...) / torch.from_numpy(a) / a.astype(...) / a.float() -> a
            while True:
                if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr in (
                        "astype", "float", "copy", "clone", "to") and v.func.value is not None:
                    v = v.func.value
                elif isinstance(v, ast.Subscript) and not isinstance(v.slice, ast.Tuple):     # a[perm[:k]]: rows
                    v = v.value
                elif isinstance(v, ast.Call) and (dotted(v.func) or "").split(".")[-1] in (
                        "tensor", "from_numpy", "as_tensor", "asarray", "array", "ascontiguousarray") and v.args:
                    v = v.args[0]
                else:
                    return v
        grew = True
        while grew:
            grew = False
            for n in trees.walk(scope):
                if (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                        and n.targets[0].id not in names):
                    b = base(n.value)
                    if isinstance(b, ast.Name) and b.id in names:
                        names.add(n.targets[0].id)
                        grew = True
        hi = None
        for n in trees.walk(scope):
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in names \
                    and isinstance(n.slice, ast.Tuple) and len(n.slice.elts) == 2:
                c = n.slice.elts[1]
                vals = [c.lower, c.upper] if isinstance(c, ast.Slice) else [c]
                for v in vals:
                    k = self.const_value(v) if v is not None else None
                    if k is None:
                        continue
                    if k < 0:
                        return None
                    k = k + 1 if not isinstance(c, ast.Slice) else k
                    hi = k if hi is None else max(hi, k)
        return hi


# ---------------------------------------------------------------------- naming helpers
def aleron_base(n: str) -> str:
    if n in KEYWORDS or n in BUILTINS or n in ("self_",):
        return n + "_"
    return n


def ctx_bind(ctx: Ctx, pyname: str) -> str:
    """A new Aleron name for a (re)assignment of `pyname` (Aleron has no shadowing: x, x2, x3, ...)."""
    if pyname == "self":
        ctx.names["self"] = "self"
        return "self"
    base = aleron_base(pyname)
    if base in ctx.tr.models or base in ctx.tr.fns.values() or any(base == c[0] for c in ctx.tr.consts.values()):
        base = base + "_"
    n = ctx.counts.get(base, 0)
    while True:
        n += 1
        k = base if n == 1 else f"{base}{n}"
        if k not in ctx.used:
            break
    ctx.counts[base] = n
    ctx.used.add(k)
    ctx.names[pyname] = k
    if k != pyname:
        names = ctx.tr.pynames
        names[k] = pyname if names.get(k, pyname) == pyname else None
    return k


def keep_vars(ctx: Ctx, saved: dict) -> dict:
    """After a block: names bound inside it go out of scope, `var`s keep their (single) name."""
    out = dict(saved)
    for n in ctx.vars:
        if n in ctx.names:
            out[n] = ctx.names[n]
    return out


def find_vars(ctx: Ctx, body, params: set) -> None:
    """Names assigned again inside a nested block (a loop or an if) need `var`; straight-line rebinding gets a
    new name instead (x = f(x) -> let x2 = f(x)), so its type may change."""
    first: dict = {}
    top: list = []       # (index, name, line) of top-level assignments
    inner: dict = {}     # name -> index of the last top-level statement that assigns it inside a block
    def visit(stmts, depth):
        for st in stmts:
            for t in targets(st):
                if t in first:
                    if depth > first[t]:
                        ctx.vars.add(t)
                else:
                    first[t] = depth
                    if t in params and depth > 0:
                        ctx.vars.add(t)
            if depth == 0:
                i = len(top)
                for t in targets(st):
                    top.append((i, t, st.lineno))
                for sub in nested(st):
                    for n in trees.walk(ast.Module(body=list(sub), type_ignores=[])):
                        for t in targets(n) if isinstance(n, ast.stmt) else []:
                            inner[t] = i
                top.append((i, None, 0))
            for sub in nested(st):
                visit(sub, depth + 1)
            if isinstance(st, ast.With):
                visit(st.body, depth)
    for p in params:
        first[p] = 0
    visit(body, 0)
    # after its last change inside a loop or if, a top-level `x = ...` starts a new binding (its type may change)
    for i, t, line in top:
        if t is not None and t in inner and i > inner[t]:
            ctx.fresh.add((t, line))
    ctx.vars -= params - {n for n in ctx.vars if n in params and False}
    # a parameter reassigned in a loop: copy it into a var first
    for p in params:
        pass


def targets(st) -> list:
    out = []
    if isinstance(st, ast.Assign):
        for t in st.targets:
            out += [n.id for n in trees.walk(t) if isinstance(n, ast.Name)]
    elif isinstance(st, (ast.AugAssign, ast.AnnAssign)) and isinstance(st.target, ast.Name):
        out.append(st.target.id)
    elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Subscript) and isinstance(st.target.value, ast.Name):
        out.append(st.target.value.id)       # curves[li] += row: a new value of curves
    elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute) \
            and st.value.func.attr == "load_state_dict" and isinstance(st.value.func.value, ast.Name):
        out.append(st.value.func.value.id)
    return out


def nested(st) -> list:
    if isinstance(st, ast.For):
        return [st.body]
    if isinstance(st, ast.If):
        return [st.body, st.orelse]
    if isinstance(st, ast.While):
        return [st.body]
    return []


def translate(src: str, path: str = "<input>") -> tuple[str, list, list]:
    """-> (aleron source, py line of every aleron line, notes). Raises Unsupported."""
    text, lmap, notes, _ = translate_names(src, path)
    return text, lmap, notes


def translate_names(src: str, path: str = "<input>") -> tuple[str, list, list, dict]:
    """translate(), plus aleron name -> python name for names the translation renamed."""
    return translate_files(src, path)[:4]


def translate_files(src: str, path: str = "<input>", allow_net=()) -> tuple[str, list, list, dict, dict]:
    """translate_names(), plus the files the translation needs next to the .ale: {file name: text}."""
    tr = Translator(src, path)
    try:
        tr.run()
    except Unsupported as first:
        # the statements before the model use what Aleron has not (strings, dicts): they run as Python
        from .pyprep import plan
        from .pysafe import safety_checks
        if safety_checks(src, allow_net):        # the probe runs the program's code: only code that passed
            raise
        err, tried = first, set()
        while True:
            p = plan(src, path, err.line)
            if p is None or tuple(map(tuple, p["lines"])) in tried:
                raise err
            tried.add(tuple(map(tuple, p["lines"])))
            tr = Translator(src, path, p)
            try:
                tr.run()
                break
            except Unsupported as u:
                err = u
        tr.notes.append(f"lines {p['lines'][0][0]}-{p['last']} (before the model) use Python values Aleron does not "
                        f"have: they run as Python in {p['file']} (`extern`), and Aleron checks the rest")
        for k, v in p["consts"].items():
            tr.notes.append(f"`{k}` is {v} in this data (read when translating, like a CSV's column count)")
    text, lmap = tr.aleron()
    names = {k: v for k, v in tr.pynames.items() if v}
    for k, v in tr.variants.items():
        names.setdefault(k, v)
    files = {tr.prep["file"]: tr.prep["module"]} if tr.prep is not None else {}
    return text, lmap, tr.notes, names, files
