# Statements, operators, strings, match, pipe

- `let` immutable, `var` mutable (`x = e`). No shadowing; no reuse of builtin/function names.
- `if c { a } else if d { b } else { c }` is an expression; as a statement it needs no `else` and may update `var`s or `break`. Conditions are `Bool`.
- `match r {` with `ok(v) => ...` and `err(e) => ...` (or `_ =>`) arms, one per line; an arm is an expression or `{ block }`. `_` ignores a value.
- `r?` unwraps ok or returns the err from the fn (any fn, including `main`). Loops: `for i in a..b` (Int range, b excluded), `for v in [x, y, z]` (a literal list of values of one type, e.g. settings to try), `for (xb, yb) in batches(...)`. `break` leaves the innermost `for`; `return e` exists. A bare expression statement discards its value (`step(opt, loss)`); discarding a `Result` warns (W0503): add `?`. An `err` reaching `main` prints `error: <message>` (stdout), exit code 1. Several files read in a row: one `?` each, no nested `match`.
- Strings: `"epoch={e} loss={loss}"` interpolates any expression (no quotes inside `{}`; `{{` `}}` for braces). `Str + Str` also works. Floats print with 6 significant digits (`1.0` → `1`), a rank-0 tensor as its number, Bools as `true`/`false`; `print(a, b)` separates with spaces.
- Operators: `+ - * / %` (Int `/` floors), `@` matmul (batched over leading dims), `== != < <= > >=`, `and or not`. Tensor ⊕ tensor broadcasts (numpy rules, same dtype), except `[N, 1] ⊕ [N]` → `[N, N]` is E0306 (make shapes equal; write `[N, 1] ⊕ [1, N]` if pairwise is meant). Tensor ⊕ scalar ok (Float needs a float tensor).
- Pipe: `x |> f(a, k=1)` = `f(x, a, k=1)`; one-tensor builtins work bare (`|> relu |> flatten`); a line starting with `|>` continues the previous one. Keyword args: `f(x, dim=1)`.
