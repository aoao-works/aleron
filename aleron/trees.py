"""Walking the tree of a Python program: what ast.walk gives, in less time."""
import ast
from ast import AST


def walk(node):
    todo = [node]
    for n in todo:                           # it grows meanwhile
        yield n
        for f in n._fields:
            v = getattr(n, f, None)
            if v.__class__ is list:
                todo += [x for x in v if isinstance(x, AST)]
            elif isinstance(v, AST):
                todo.append(v)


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
