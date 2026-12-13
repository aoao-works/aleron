"""Lexer. Newlines are significant, except inside ( ) and [ ].

A block is `{ ... }`, or, as in Python, `:` at the end of a line and indented lines below it. The second form
becomes the first one here (`{` for the colon, `}` where the indentation ends), so the parser sees one form.
Python's other spellings are read too: `def`, `True` / `False`, `#` comments, '...' strings, f"..." strings.
"""
from __future__ import annotations

import re
from .record import dataclass

from .diagnostics import Diag, AleronError

KEYWORDS = {
    "fn", "let", "var", "const", "model", "api", "extern", "use", "uses", "if", "else", "for", "in",
    "match", "return", "break", "continue", "true", "false", "and", "or", "not", "while", "struct", "enum",
}

# Longest first.
OPS = [
    "->", "=>", "|>", "<<=", ">>=", "|=", "&=", "^=", "<<", ">>", "..", "==", "!=", "<=", ">=", "+=", "-=", "*=", "//=", "/=", "**", "//",
    "<", ">", "+", "-", "*", "/", "%", "@", "=", "(", ")", "[", "]",
    "{", "}", ",", ":", ".", "?", "|", "&", "^", ";",
]

_LINE_END = re.compile(r"[ \t\r]*((#|//)[^\n]*)?(\n|$)")
_NUM = re.compile(r"\d+(\.\d+)?([eE][+-]?\d+)?")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TIMES = re.compile(r"\{\d+(,\d*)?\}")
_FSTR = re.compile(r"""(?<!\w)[fF][rR]?["']""")
_PYTHON = re.compile(r"^(?:def|class|import|from) ", re.M)
_BRACES = re.compile(r"^(?:fn|struct|enum|api|extern) |//[^\n]*[a-z] [a-z]+ [a-z]", re.M)
_PY_KW = {"def": "fn", "True": "true", "False": "false"}
# `//` starts a comment at the start of a line, after two spaces, and before words; after code it is floor division
_WORD = r"(?!(?:if|else|and|or|in|not|is|for)\b)[A-Za-z_][\w'`-]*"
_PROSE = re.compile(rf"//\s*(?:{_WORD},?\s+{_WORD}|[^\w\s(\"'=-]|$)")
_OPERAND = re.compile(r"//\s*(?:(\d+)\s*(?:[)\]:,+*%-].*)?|[a-z_]\w*\s*(?:[)\]]+.*|:))$")


def is_comment(src: str, i: int, line: str) -> bool:
    """Is the `//` at src[i], after some code on its line, a comment?"""
    return bool(_PROSE.match(line)) or src[i - 2:i] == "  " and not _OPERAND.match(line)
_CODE = re.compile(r"\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})")
_ESC = {"0": "\0", "'": "'", "r": "\r", "n": "\n", "t": "\t", '"': '"', "\\": "\\"}


@dataclass
class Tok:
    kind: str  # ident | kw | int | float | str | op | nl | eof
    val: str
    line: int
    col: int
    py: bool = False    # spelled Python's way: `def`, or a block that starts with `:`


def describe(t: Tok) -> str:
    if t.kind == "eof":
        return "end of file"
    if t.kind == "nl":
        return "newline"
    if t.kind == "str":
        return f'string "{t.val}"'
    return f"`{t.val}`"


def lex(src: str, braces: bool | None = None) -> list[Tok]:
    """braces: do plain "..." strings interpolate `{x}`? Not in a program that writes f"..." strings."""
    toks: list[Tok] = []
    if braces is None:
        braces = not _FSTR.search(src)
    python = bool(_PYTHON.search(src)) and not _BRACES.search(src)      # there, `//` after code only divides
    prefix = ""                       # of the string that comes next: f, r
    i, line, col, depth, n = 0, 1, 1, 0, len(src)
    blocks: list = []        # open blocks: None for `{`, [indent of its first line or None, indent of its header]
    first, indent = True, 0  # at the first token of a line; the indentation of the current line

    def newline() -> None:
        if toks and toks[-1].kind != "nl":
            toks.append(Tok("nl", "\n", line, col))

    def dedent(to: int) -> None:
        """A line starts at column `to`: close the indentation blocks it is outside of."""
        while blocks and blocks[-1] is not None:
            if blocks[-1][0] is None:
                if to > blocks[-1][1]:
                    blocks[-1][0] = to
                    return
                if to < 0:
                    fail("expected an indented block before the end of the file")
                fail("expected an indented block after `:`")
            if to >= blocks[-1][0]:
                return
            blocks.pop()
            newline()
            toks.append(Tok("op", "}", line, col))
            toks.append(Tok("nl", "\n", line, col))


    def fail(msg: str) -> None:
        raise AleronError(Diag("E0001", msg, line, col))

    if not src.isascii():
        from .veil import unseen
        if bad := unseen(src):
            raise AleronError(Diag("E0706", "a character that nobody sees hides what is written here", src.count("\n", 0, bad.start()) + 1,
                                   bad.start() - src.rfind("\n", 0, bad.start()), fix="take it out"))
    while i < n:
        c = src[i]
        if c == "\n":
            if depth == 0 and toks and toks[-1].kind != "nl":
                toks.append(Tok("nl", "\n", line, col))
            i += 1
            line += 1
            col = 1
            first = True
            continue
        if c in " \t\r":
            i += 1
            col += 1
            continue
        if c == "#" or src.startswith("//", i):
            end = src.find("\n", i)
            end = n if end < 0 else end
            if first or c == "#" or not python and is_comment(src, i, src[i:end].rstrip()):
                col += end - i
                i = end
                continue
        if first:
            first = False
            if depth == 0:
                indent = col - 1
                dedent(indent)
        if c.isdigit() and c.isascii():
            text = _NUM.match(src, i).group(0)
            kind = "float" if ("." in text or "e" in text.lower()) else "int"
            toks.append(Tok(kind, text, line, col))
            i += len(text)
            col += len(text)
            continue
        if c.isalpha() and c.isascii() or c == "_":
            text = _IDENT.match(src, i).group(0)
            if text.lower() in ("f", "r", "fr", "rf") and src[i + len(text):i + len(text) + 1] in ('"', "'"):
                prefix = text.lower()
                i += len(text)
                col += len(text)
                continue
            if text in _PY_KW:
                toks.append(Tok("kw", _PY_KW[text], line, col, True))
                i += len(text)
                col += len(text)
                continue
            toks.append(Tok("kw" if text in KEYWORDS else "ident", text, line, col))
            i += len(text)
            col += len(text)
            continue
        if src.startswith('"""', i) or src.startswith("'''", i):      # a docstring: taken as it is, no `{...}`
            end = src.find(src[i:i + 3], i + 3)
            if end < 0:
                fail("unterminated string")
            text = src[i + 3:end]
            prefix = ""
            toks.append(Tok("str", text, line, col))
            line += text.count("\n")
            col = col + end + 3 - i if "\n" not in text else end + 3 - src.rfind("\n", i, end)
            i = end + 3
            continue
        if c in "\"'":
            quote = c
            j, buf, parts = i + 1, [], []      # parts: ("text", s) / ("expr", source, column offset)
            raw, formatted, prefix = "r" in prefix, "f" in prefix, ""
            plain = not formatted and (raw or not braces)
            while j < n and src[j] != quote:
                if src[j] == "\n":
                    fail("unterminated string")
                if plain and src[j] in "{}":
                    buf.append(src[j])
                    j += 1
                    continue
                if src[j] == "{" and not formatted and (times := _TIMES.match(src, j)):      # "\\d{4}": a pattern
                    buf.append(times[0])
                    j = times.end()
                    continue
                if src[j] in "{}" and src[j + 1:j + 2] == src[j]:      # {{ and }} are literal braces
                    buf.append(src[j])
                    j += 2
                    continue
                if src[j] == "}":
                    fail("a lone `}` in a string: write `}}` for a literal brace")
                if src[j] == "{":                                     # "loss={loss}": interpolation
                    k, deep = j + 1, 0
                    while k < n and src[k] != "\n" and (src[k] != "}" or deep):
                        deep += (src[k] == "{") - (src[k] == "}")
                        if src[k] in "\"'":                            # a string inside: "{str_join(xs, ", ")}"
                            q, k = src[k], k + 1
                            while k < n and src[k] != q and src[k] != "\n":
                                k += 2 if src[k] == "\\" else 1
                        k += 1
                    if k >= n or src[k] != "}":
                        fail("unterminated `{` in a string: close it with `}`, or write `{{` for a literal brace")
                    parts.append(("text", "".join(buf)))
                    buf = []
                    parts.append(("expr", src[j + 1:k], j + 1 - i))
                    j = k + 1
                    continue
                if src[j] == "\\" and j + 1 < n and (code := _CODE.match(src, j)) and not raw:      # \x1b, \u00e9
                    buf.append(chr(int(code.group(0)[2:], 16)))
                    j = code.end()
                elif src[j] == "\\" and j + 1 < n:
                    esc = _ESC.get(src[j + 1])
                    buf.append("\\" + src[j + 1] if esc is None or raw else esc)      # "\d" is as in Python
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
        if c == ";" and depth == 0 and not _BRACES.search(src) and (not blocks or blocks[-1] is None or blocks[-1][0] is not None):
            newline()                                                 # a = 1; b = 2
            i += 1
            col += 1
            continue
        for op in OPS:
            if src.startswith(op, i):
                if op in "([":
                    depth += 1
                elif op in ")]":
                    depth = max(0, depth - 1)
                elif op == "{" and depth == 0:
                    blocks.append(None)
                elif op == "}" and depth == 0:
                    if blocks and blocks[-1] is not None and blocks[-1][0] is not None:
                        dedent(-1 if len(blocks) < 2 else blocks[-1][1])
                    if blocks:
                        blocks.pop()
                elif op == ":" and depth == 0 and _LINE_END.match(src, i + 1):
                    blocks.append([None, indent])
                    op = "{"
                toks.append(Tok("op", op, line, col, op == "{" and c == ":"))
                op = src[i:i + len(op)]
                i += len(op)
                col += len(op)
                break
        else:
            fail(f"unexpected character `{c}`")
    dedent(-1)
    newline()
    toks.append(Tok("eof", "", line, col))
    return toks
