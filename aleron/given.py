"""Names that a Python program saved as .ale may use without importing them.

    missing(src, tree)  the import statements that the program would need
    program(src)        the program as Python runs it, with those imports in front
"""
from __future__ import annotations

import ast
import builtins
import symtable

from . import trees

TORCH = {"torch": "import torch", "nn": "from torch import nn", "F": "import torch.nn.functional as F",
         "optim": "from torch import optim", "Tensor": "from torch import Tensor",
         "DataLoader": "from torch.utils.data import DataLoader", "TensorDataset": "from torch.utils.data import TensorDataset"}
OTHER = {"np": "import numpy as np",
         **{m: f"import {m}" for m in "math random re json csv sys os time string itertools functools collections statistics "
                                      "heapq bisect datetime decimal fractions operator copy textwrap io calendar hashlib base64 uuid "
                                      "unicodedata struct queue types cmath glob fnmatch typing dataclasses enum abc contextlib "
                                      "pathlib logging argparse traceback".split()},
         **{n: f"from {m} import {n}" for m, ns in {
             "collections": "Counter defaultdict deque OrderedDict namedtuple ChainMap", "pathlib": "Path",
             "datetime": "date timedelta timezone", "io": "StringIO BytesIO", "re": "compile findall finditer fullmatch",
             "math": "sqrt floor ceil pi inf nan gcd lcm factorial comb isqrt log2 log10 hypot",
             "statistics": "mean median stdev pstdev", "string": "ascii_lowercase ascii_uppercase ascii_letters digits punctuation",
             "operator": "itemgetter attrgetter", "textwrap": "dedent wrap", "sys": "argv stdin stdout stderr",
             "random": "randint randrange choice uniform", "pprint": "pprint",
             "itertools": "permutations combinations product accumulate chain groupby zip_longest count cycle islice pairwise "
                          "takewhile dropwhile starmap filterfalse",
             "functools": "reduce lru_cache cache partial wraps cmp_to_key total_ordering cached_property", "dataclasses": "dataclass field asdict astuple",
             "decimal": "Decimal ROUND_HALF_UP ROUND_HALF_EVEN ROUND_DOWN getcontext", "fractions": "Fraction", "heapq": "heappush heappop heapify heappushpop heapreplace nlargest nsmallest",
             "bisect": "bisect bisect_left bisect_right insort", "typing": "Optional Any Callable Iterable Iterator List Dict Set Tuple "
             "Union NamedTuple TypedDict Sequence Mapping Generator", "enum": "Enum IntEnum auto",
             "abc": "ABC abstractmethod", "contextlib": "contextmanager suppress"}.items() for n in ns.split()}}
OWN = "read_csv batches step accuracy copy save_model load_model adam adamw sgd cross_entropy mse shuffle read_file".split()


def free(src: str) -> set:
    """The names this Python program reads and nobody gives a value."""
    table = symtable.symtable(src, "<main>", "exec")
    known, read, todo = set(dir(builtins)), set(), [table]
    for t in todo:
        todo += t.get_children()
        for s in t.get_symbols():
            if (t is table or s.is_declared_global()) and (s.is_assigned() or s.is_imported() or s.is_namespace()):
                known.add(s.get_name())
            if s.is_referenced() and (t is table or s.is_global()):
                read.add(s.get_name())
    return read - known


def missing(src: str, tree) -> list:
    names = free(src)
    out = [TORCH[n] for n in TORCH if n in names] + [OTHER[n] for n in OTHER if n in names and n != "copy"]
    if "copy" in names and any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "copy"
                               for n in trees.walk(tree)):
        out.append("import copy")
        names.discard("copy")
    for m in ("datetime", "time", "bisect", "pprint"):                  # a module, and something in it
        if m in names and as_function(tree, m):
            out = [x for x in out if not x.endswith(f"import {m}")] + [f"from {m} import {m}"]
        elif m in names:
            out = [x for x in out if not x.endswith(f"import {m}")] + [f"import {m}"]
    own = [n for n in OWN if n in names] if torch_style(src) else []
    if own:
        out.append(f"from aleron.torchlib import {', '.join(own)}")
    return out


def as_function(tree, name) -> bool:
    """Is `name` called, or is it the class `datetime`: `datetime.now()`?"""
    import datetime
    ways = [n for n in trees.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == name]
    return not any(not hasattr(datetime.datetime, n.attr) for n in ways) if name == "datetime" else not ways


def gives(text: str) -> list:
    return [a.asname or a.name for n in ast.parse(text).body for a in n.names]


def torch_style(src: str) -> bool:
    """Is this PyTorch, without a word that only Aleron has?"""
    try:
        tree = ast.parse(src)
        return bool({"nn", "torch"} & (free(src) | {(a.asname or a.name).split(".")[0] for n in trees.walk(tree) if isinstance(
            n, (ast.Import, ast.ImportFrom)) for a in n.names}))
    except (SyntaxError, ValueError):
        return False


def lone_main(tree) -> bool:
    """`def main()` that nothing calls: Aleron runs it."""
    return any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body) and not any(
        isinstance(n, ast.Name) and n.id == "main" for n in trees.walk(tree))


def program(src: str):
    """The tree of a program saved as .ale, with the imports it lacks."""
    tree = ast.parse(src)
    if lone_main(tree):
        tree.body += ast.parse("\n" * src.count("\n") + "\nmain()").body
    new = [s for text in missing(src, tree) for s in ast.parse(text).body]
    if new:
        for s in new:
            for n in trees.walk(s):
                if hasattr(n, "lineno"):
                    n.lineno = n.end_lineno = 1
                    n.col_offset = n.end_col_offset = 0
        at = 0
        while at < len(tree.body) and (isinstance(tree.body[at], ast.ImportFrom) and tree.body[at].module == "__future__" or
                                       at == 0 and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)):
            at += 1
        tree.body[at:at] = new
    return tree
