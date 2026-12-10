"""Walking the tree of a Python program: what ast.walk gives, in less time."""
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
