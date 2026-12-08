"""Lexer. Newlines are significant, except inside ( ) and [ ]."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .diagnostics import Diag, AileronError

KEYWORDS = {
    "fn", "let", "var", "const", "model", "api", "extern", "use", "uses", "if", "else", "for", "in",
    "match", "return", "break", "true", "false", "and", "or", "not",
}

# Longest first.
OPS = [
    "->", "=>", "|>", "..", "==", "!=", "<=", ">=",
    "<", ">", "+", "-", "*", "/", "%", "@", "=", "(", ")", "[", "]",
    "{", "}", ",", ":", ".", "?",
]

_NUM = re.compile(r"\d+(\.\d+)?([eE][+-]?\d+)?")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ESC = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


@dataclass
class Tok:
    kind: str  # ident | kw | int | float | str | op | nl | eof
    val: str
    line: int
    col: int


def describe(t: Tok) -> str:
    if t.kind == "eof":
        return "end of file"
    if t.kind == "nl":
        return "newline"
    if t.kind == "str":
        return f'string "{t.val}"'
    return f"`{t.val}`"


def lex(src: str) -> list[Tok]:
    toks: list[Tok] = []
    i, line, col, depth, n = 0, 1, 1, 0, len(src)

    def fail(msg: str) -> None:
        raise AileronError(Diag("E0001", msg, line, col))

    while i < n:
        c = src[i]
        if c == "\n":
            if depth == 0 and toks and toks[-1].kind != "nl":
                toks.append(Tok("nl", "\n", line, col))
            i += 1
            line += 1
            col = 1
            continue
        if c in " \t\r":
            i += 1
            col += 1
            continue
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c.isdigit():
            text = _NUM.match(src, i).group(0)
            kind = "float" if ("." in text or "e" in text.lower()) else "int"
            toks.append(Tok(kind, text, line, col))
            i += len(text)
            col += len(text)
            continue
        if c.isalpha() or c == "_":
            text = _IDENT.match(src, i).group(0)
            toks.append(Tok("kw" if text in KEYWORDS else "ident", text, line, col))
            i += len(text)
            col += len(text)
            continue
        if c == '"':
            j, buf, parts = i + 1, [], []      # parts: ("text", s) / ("expr", source, column offset)
            while j < n and src[j] != '"':
                if src[j] == "\n":
                    fail("unterminated string")
                if src[j] in "{}" and src[j + 1:j + 2] == src[j]:      # {{ and }} are literal braces
                    buf.append(src[j])
                    j += 2
                    continue
                if src[j] == "}":
                    fail("a lone `}` in a string: write `}}` for a literal brace")
                if src[j] == "{":                                     # "loss={loss}": interpolation
                    k = j + 1
                    while k < n and src[k] not in '}"\n':
                        k += 1
                    if k < n and src[k] == '"' and '}' in src[k:src.find("\n", k) % (n + 1)]:
                        fail("a `{...}` in a string cannot contain quotes: bind the value with `let` first")
                    if k >= n or src[k] != "}":
                        fail("unterminated `{` in a string: close it with `}`, or write `{{` for a literal brace")
                    parts.append(("text", "".join(buf)))
                    buf = []
                    parts.append(("expr", src[j + 1:k], j + 1 - i))
                    j = k + 1
                    continue
                if src[j] == "\\" and j + 1 < n:
                    esc = _ESC.get(src[j + 1])
                    if esc is None:
                        fail(f"unknown escape `\\{src[j + 1]}` (use \\n \\t \\\" \\\\)")
                    buf.append(esc)
                    j += 2
                else:
                    buf.append(src[j])
                    j += 1
            if j >= n:
                fail("unterminated string")
            if parts:
                toks.append(Tok("fstr", parts + [("text", "".join(buf))], line, col))
            else:
                toks.append(Tok("str", "".join(buf), line, col))
            col += j + 1 - i
            i = j + 1
            continue
        for op in OPS:
            if src.startswith(op, i):
                if op in "([":
                    depth += 1
                elif op in ")]":
                    depth = max(0, depth - 1)
                toks.append(Tok("op", op, line, col))
                i += len(op)
                col += len(op)
                break
        else:
            fail(f"unexpected character `{c}`")
    if toks and toks[-1].kind != "nl":
        toks.append(Tok("nl", "\n", line, col))
    toks.append(Tok("eof", "", line, col))
    return toks
