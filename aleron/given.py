"""Names that a Python program saved as .ale may use without importing them.

    missing(src, tree)  the import statements that the program would need
    program(src)        the program as Python runs it, with those imports in front
"""
from __future__ import annotations

import ast
import builtins
import symtable

TORCH = {"torch": "import torch", "nn": "from torch import nn", "F": "import torch.nn.functional as F",
         "optim": "from torch import optim", "Tensor": "from torch import Tensor",
         "DataLoader": "from torch.utils.data import DataLoader", "TensorDataset": "from torch.utils.data import TensorDataset"}
OTHER = {"np": "import numpy as np",
         **{m: f"import {m}" for m in "math random re json csv sys os time string itertools functools collections statistics "
                                      "heapq bisect datetime decimal fractions operator copy textwrap".split()},
         **{n: f"from {m} import {n}" for m, ns in {
             "collections": "Counter defaultdict deque OrderedDict namedtuple", "pathlib": "Path",
             "itertools": "permutations combinations product accumulate chain groupby zip_longest count cycle islice",
             "functools": "reduce lru_cache cache partial wraps cmp_to_key", "dataclasses": "dataclass field",
             "decimal": "Decimal", "fractions": "Fraction", "heapq": "heappush heappop heapify",
             "bisect": "bisect_left bisect_right", "typing": "Optional Any Callable Iterable", "enum": "Enum",
             "abc": "ABC abstractmethod", "contextlib": "contextmanager"}.items() for n in ns.split()}}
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
                               for n in ast.walk(tree)):
        out.append("import copy")
        names.discard("copy")
    own = [n for n in OWN if n in names] if torch_style(src) else []
    if own:
        out.append(f"from aleron.torchlib import {', '.join(own)}")
    return out


def gives(text: str) -> list:
    return [a.asname or a.name for n in ast.parse(text).body for a in n.names]


def torch_style(src: str) -> bool:
    """Is this PyTorch, without a word that only Aleron has?"""
    try:
        tree = ast.parse(src)
        return bool({"nn", "torch"} & (free(src) | {(a.asname or a.name).split(".")[0] for n in ast.walk(tree) if isinstance(
            n, (ast.Import, ast.ImportFrom)) for a in n.names}))
    except (SyntaxError, ValueError):
        return False


def program(src: str):
    """The program's tree, with the imports it lacks."""
    tree = ast.parse(src)
    new = [s for text in missing(src, tree) for s in ast.parse(text).body]
    if new:
        for s in new:
            for n in ast.walk(s):
                if hasattr(n, "lineno"):
                    n.lineno = n.end_lineno = 1
                    n.col_offset = n.end_col_offset = 0
        at = 0
        while at < len(tree.body) and (isinstance(tree.body[at], ast.ImportFrom) and tree.body[at].module == "__future__" or
                                       at == 0 and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)):
            at += 1
        tree.body[at:at] = new
    return tree
