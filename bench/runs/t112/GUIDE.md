# Aleron (for AI authors)

**Write plain Python, minus imports, classes and training boilerplate.** All of Python's operators, statements, f-string formats, slices, comprehensions, sets, builtin functions and str / list / dict methods work and print as in Python. Do not wonder whether one exists: write it as in Python, and `aleron check f.ale` reports every mistake with its fix. Nothing else needs reading.

Not as in Python:
- No import, class, `try`, `with open`, None, `global`, `print(end=)`. Data: `struct Item: name: Str, price: Float`, then `Item("tea", 2.5)`.
- What can fail gives a Result: `int("12x")`, `float("x")`, `read_file(p)`, `write_file(p, text)`, `http_get(url)`. `?` takes the value and ends the program with the error (in a fn: returns the error; that fn then returns `ok(v)` or `err("why")`). Or match it, as below.
- One name keeps one type. `b = a` copies a list or dict.
```aleron
def price(line):
    name, p = line.split(",")
    if name == "": return err("no name")
    ok((name, float(p)?))          # the last expression is the value; `return` works too

total = 0.0
for line in read_file("menu.txt")?.splitlines():
    match price(line):
        ok((name, p)): total += p
        err(e): print(f"bad line: {e}")
print(f"{total:.2f}")
```
Machine learning: `aleron guide ml` (this page and more). Topics, only when the checker points there: `aleron guide` types syntax effects dataflow layers builtins extern files api python full
