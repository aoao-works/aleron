"""Regular expressions, for pyjs.py: one of Python's as one of JavaScript's.

    pattern(text, flags) -> Pattern, or None where JavaScript has nothing that does the same

Python's own parser reads the expression. Classes such as `\\w` mean ASCII in JavaScript: a program that uses one on
other text goes back to Python at run time (`ascii`).
"""
from __future__ import annotations

import re
import re._constants as C
import re._parser as P

CLASSES = {C.CATEGORY_DIGIT: "0-9", C.CATEGORY_WORD: "A-Za-z0-9_", C.CATEGORY_SPACE: "\\t-\\r\\x1c- "}
NEGATED = {C.CATEGORY_NOT_DIGIT: "0-9", C.CATEGORY_NOT_WORD: "A-Za-z0-9_", C.CATEGORY_NOT_SPACE: "\\t-\\r\\x1c- "}


class Cannot(Exception):
    pass


class Pattern:
    """source, flags: of the RegExp; names: group -> number; some: the groups that may take no part in a match;
    order: the groups as they close; ascii: only right for ASCII text; safe: an empty match means there is no longer one."""
    def __init__(self, text, flags):
        self.ascii, self.safe, self.order, self.some = False, True, [], set()
        tree = P.parse(text, flags)
        self.n, self.names = tree.state.groups - 1, dict(tree.state.groupdict)
        f = tree.state.flags
        if f & (re.LOCALE | re.ASCII) or f & re.IGNORECASE and not text.isascii():
            raise Cannot
        self.multi, self.dot = bool(f & re.MULTILINE), bool(f & re.DOTALL)
        self.flags = "i" if f & re.IGNORECASE else ""
        self.ascii = bool(self.flags)
        self.source = self.seq(tree, False, False) or "(?:)"

    def seq(self, items, maybe, loop) -> str:
        """maybe: may this take no part in a match? loop: is it in something that repeats?"""
        return "".join(self.one(op, av, maybe, loop) for op, av in items)

    def one(self, op, av, maybe, loop) -> str:
        if op is C.LITERAL:
            return lit(av)
        if op is C.NOT_LITERAL:
            return f"[^{lit(av)}]"
        if op is C.ANY:
            return "[^]" if self.dot else "[^\\n]"
        if op is C.IN:
            return self.group_of(av)
        if op is C.BRANCH:
            self.safe = False
            return "(?:" + "|".join(self.seq(x, True, loop) for x in av[1]) + ")"
        if op is C.SUBPATTERN:
            g, add, off, body = av
            if add or off:
                raise Cannot
            if g is None:
                return f"(?:{self.seq(body, maybe, loop)})"
            if loop and maybe:
                raise Cannot                 # JavaScript forgets what the group held the last time round
            out = self.seq(body, maybe, loop)
            self.order.append(g)
            if maybe:
                self.some.add(g)
            return f"({out})"
        if op in (C.MAX_REPEAT, C.MIN_REPEAT):
            lo, hi, body = av
            if op is C.MIN_REPEAT:
                self.safe = False
            before = len(self.order)
            if hi > 1 and body.getwidth()[0] == 0:
                raise Cannot                 # what the last, empty, turn of a loop does
            out = self.seq(body, maybe or lo == 0 and hi == 1, loop or hi > 1)
            if len(self.order) > before and lo == 0:
                self.some.update(self.order[before:])
            if not (len(body) == 1 and body[0][0] in (C.LITERAL, C.NOT_LITERAL, C.ANY, C.IN) or len(body) == 1 and
                    body[0][0] is C.SUBPATTERN and body[0][1][0] is not None):
                out = f"(?:{out})"
            times = {(0, 1): "?"}.get((lo, hi)) or ({0: "*", 1: "+"}.get(lo, f"{{{lo},}}") if hi is C.MAXREPEAT else f"{{{lo},{hi}}}")
            return out + times + ("?" if op is C.MIN_REPEAT else "")
        if op is C.GROUPREF:
            if av in self.some:
                raise Cannot                 # JavaScript lets it match nothing
            return f"(?:\\{av})"
        if op in (C.ASSERT, C.ASSERT_NOT):
            way, body = av
            before = len(self.order)
            out = f"(?{'<' if way < 0 else ''}{'=' if op is C.ASSERT else '!'}{self.seq(body, maybe, loop)})"
            if len(self.order) > before and (op is C.ASSERT_NOT or way < 0):
                raise Cannot
            return out
        if op is C.AT:
            if av in (C.AT_BOUNDARY, C.AT_NON_BOUNDARY):
                self.ascii = True
                return "\\b" if av is C.AT_BOUNDARY else "\\B"
            return {C.AT_BEGINNING: "(?<![^\\n])" if self.multi else "(?<![^])", C.AT_BEGINNING_STRING: "(?<![^])",
                    C.AT_END: "(?![^\\n])" if self.multi else "(?=\\n?(?![^]))", C.AT_END_STRING: "(?![^])"}[av]
        raise Cannot

    def group_of(self, av) -> str:
        out, neg = "", False
        for op, x in av:
            if op is C.NEGATE:
                neg = True
            elif op is C.LITERAL:
                out += lit(x)
            elif op is C.RANGE:
                out += f"{lit(x[0])}-{lit(x[1])}"
            elif op is C.CATEGORY and x in CLASSES:
                self.ascii = True
                out += CLASSES[x]
            elif op is C.CATEGORY and x in NEGATED and len(av) == 1:
                self.ascii = True
                return f"[^{NEGATED[x]}]"
            elif op is C.CATEGORY and x in NEGATED and not neg:
                self.ascii = True
                back = {C.CATEGORY_NOT_DIGIT: "\\D", C.CATEGORY_NOT_WORD: "\\W", C.CATEGORY_NOT_SPACE: "\\S"}[x]
                if back == "\\S":
                    raise Cannot
                out += back
            else:
                raise Cannot
        return f"[{'^' if neg else ''}{out}]"


def lit(c: int) -> str:
    if c > 0xffff:
        raise Cannot
    ch = chr(c)
    return ch if ch.isascii() and ch.isalnum() else f"\\x{c:02x}" if c < 256 else f"\\u{c:04x}"


def pattern(text: str, flags: int = 0):
    try:
        return Pattern(text, flags)
    except (Cannot, re.error, OverflowError, KeyError):
        return None


def template(text: str, p: Pattern):
    """The text that `sub` puts in, as JavaScript of the match `m`; None where it cannot be."""
    try:
        parts = P.parse_template(text, _like(p))
    except (re.error, IndexError):
        return None
    import json
    if isinstance(parts, tuple):             # Python 3.11: ([(place, group)], [text or None])
        groups, parts = parts[0], list(parts[1])
        for at, g in groups:
            parts[at] = g
    out = []
    for x in parts:
        if isinstance(x, int):
            if x:
                out.append(f'(m[{x}] ?? "")')
            else:
                out.append("m[0]")
        elif x:
            if any(ord(ch) > 0xffff for ch in x):
                return None
            out.append(json.dumps(x))
    return " + ".join(['""', *out])


def _like(p: Pattern):
    """An expression with the groups of p."""
    names = {n: k for k, n in p.names.items()}
    return re.compile("".join(f"(?P<{names[i]}>)" if i in names else "()" for i in range(1, p.n + 1)))
