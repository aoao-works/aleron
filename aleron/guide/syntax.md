# Statements, operators, strings, match, pipe

Two spellings, the same language. Python's (`def f(x):` and indented blocks, no `let`, top-level statements as the program, `#` comments, `[x for r in g for x in r]`, `a if c else b`, `xs[-1]`, `xs[::-1]`, `a, b = b, a`, `d[k] += 1`, f-strings) or braces (`fn f(x) { }`, `let` / `var`). Below: what holds in both.

- A block's last expression is its value: `return` is needed only to leave early. A fn whose parameters have no types is checked at each call.
- In Python's spelling everything means what it means in Python: `/` of two Ints is a Float, names may be given new values of another type, a List or Dict given to a def is the caller's own. A program that is Python but uses something Aleron has no form of (classes, generators, `with`, any library) is checked and run as Python.
- In braces, `/` of two Ints rounds down, and changing a List, Dict or struct a fn was given is an error: the caller would not see it. Make `ys = xs`, change `ys`, return it. After two spaces or before words, `//` is a comment.
- `x, y = line.split(",")` needs exactly as many items as names. `while queue:` is true while the List, Dict or Str holds something.

- In braces: `let` immutable, `var` mutable (`x = e`); no shadowing, no reuse of builtin/function names.
- `if c { a } else if d { b } else { c }` is an expression; as a statement it needs no `else` and may update `var`s or `break`. Conditions are `Bool`.
- `match r {` with `ok(v) => ...` and `err(e) => ...` (or `_ =>`) arms, one per line; an arm is an expression or `{ block }`. `_` ignores a value.
- `r?` unwraps ok or returns the err from the fn (any fn, including `main`). Loops: `for i in a..b` (Int range, b excluded), `for v in [x, y, z]` (a literal list of values of one type, e.g. settings to try), `for (xb, yb) in batches(...)`. `while cond { ... }` repeats while a Bool is true. `break` leaves the innermost `for` or `while`; `return e` exists. `match` also reads enums: `Circle(r) => ...`, one arm per variant or `_`. A bare expression statement discards its value (`step(opt, loss)`); discarding a `Result` warns (W0503): add `?`. An `err` reaching `main` prints `error: <message>` (stdout), exit code 1. Several files read in a row: one `?` each, no nested `match`.
- Strings: `"epoch={e} loss={loss}"` interpolates any expression (no quotes inside `{}`; `{{` `}}` for braces). `Str + Str` also works. Floats print with 6 significant digits (`1.0` → `1`), a rank-0 tensor as its number, Bools as `true`/`false`; `print(a, b)` separates with spaces.
- Operators: `+ - * / %` (Int `/` floors), `@` matmul (batched over leading dims), `== != < <= > >=`, `and or not`. Tensor ⊕ tensor broadcasts (numpy rules, same dtype), except `[N, 1] ⊕ [N]` → `[N, N]` is E0306 (make shapes equal; write `[N, 1] ⊕ [1, N]` if pairwise is meant). Tensor ⊕ scalar ok (Float needs a float tensor).
- Pipe: `x |> f(a, k=1)` = `f(x, a, k=1)`; one-tensor builtins work bare (`|> relu |> flatten`); a line starting with `|>` continues the previous one. Keyword args: `f(x, dim=1)`.
