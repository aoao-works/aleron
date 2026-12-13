"""Walking the tree of a Python program: what ast.walk gives, in less time."""
import ast
import sys
from ast import AST


class Kids(dict):
    """The fields of a class of nodes that may hold nodes (its `ctx` is left out)."""

    def __missing__(self, cls):
        no = {"ctx", "id", "attr", "arg", "kind", "type_comment", "module", "level", "conversion", "is_async", "simple", "tag", "rest"}
        self[cls] = out = () if cls is ast.Constant else tuple(
            f for f in cls._fields if f not in no and (f != "name" or cls is getattr(ast, "TypeAlias", None)))
        return out


KIDS = Kids()


def walk(node):
    todo = getattr(node, "every", None)
    if todo is not None:
        yield from todo
        return
    todo = [node]
    for n in todo:                           # it grows meanwhile
        yield n
        for f in KIDS[n.__class__]:
            v = getattr(n, f, None)
            if v.__class__ is list:
                todo += [x for x in v if isinstance(x, AST)]
            elif isinstance(v, AST):
                todo.append(v)


def children(node):
    for f in KIDS[node.__class__]:
        v = getattr(node, f, None)
        if v.__class__ is list:
            for x in v:
                if isinstance(x, AST):
                    yield x
        elif isinstance(v, AST):
            yield v


def text(n) -> str:
    """The source of an expression: ast.unparse is another module to load, and the names of most need no more than this."""
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        return f"{text(n.value)}.{n.attr}"
    return ast.unparse(n)


def same(a, b) -> bool:
    """Are these two trees the same source?"""
    if a.__class__ is not b.__class__:
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, AST):
        return all(same(getattr(a, f, None), getattr(b, f, None)) for f in a._fields if f != "ctx")
    return a == b


_parsed: dict = {}


def deep(tree, most: int = 1000) -> None:
    """Python 3.11: what walks a tree in C (symtable, compile) has no limit of its own, and a tree deeper than the stack
    stops the process (`x = 1 + 1 + ... + 1`, 20,000 times). Measured here without recursion."""
    todo = [(tree, 0)]
    while todo:
        node, d = todo.pop()
        if d > most:
            raise RecursionError("nested too deeply")
        todo.extend((c, d + 1) for c in ast.iter_child_nodes(node))


def parse(src: str):
    """The tree of a program that nobody changes: it is parsed once."""
    tree = _parsed.get(src)
    if tree is None:
        tree = ast.parse(src)
        if sys.version_info < (3, 12):
            deep(tree)
        tree.every = list(walk(tree))
        _parsed[src] = tree
    return tree
