"""Data of the fresh general tasks (invoice, weblog, cache, markdown, sudoku, routes, interp, schema, diffcsv, agenda), written once."""
import csv
import io
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def save(task, name, text):
    (DATA / task).mkdir(exist_ok=True)
    (DATA / task / name).write_text(text, encoding="utf-8", newline="\n")


def invoice(r):
    out = []
    for i in range(40):
        o = {"id": f"A{i + 1}", "customer": r.choice(["Ann", "Bob", "Cleo", "Dan", "Eve"]), "country": r.choice(["FR", "DE", "LU", "FR", "US"])}
        k = r.random()
        if k < 0.3:
            o["coupon"] = r.choice(["SAVE10", "FIVER", "THIRD", "FIVER"])
        elif k < 0.4:
            o["coupon"] = r.choice([None, "OLD5"])
        o["lines"] = [{"sku": r.choice(["pen", "ink", "cup", "bag"]), "qty": r.randint(1, 6), "price": f"{r.randint(5, 2500) / 100:.2f}"}
                      for _ in range(r.randint(1, 4))]
        if i in (7, 22):
            o["lines"] = []
        if i in (12, 30):
            o["lines"][-1]["qty"] = r.choice([0, -1])
        out.append(o)
    out[3]["lines"] = [{"sku": "cup", "qty": 1, "price": "40.00"}]
    out[3]["coupon"] = "FIVER"
    out[5].update(country="LU", lines=[{"sku": "pen", "qty": 1, "price": "0.50"}])
    out[5].pop("coupon", None)
    save("invoice", "orders.json", json.dumps(out, indent=1) + "\n")
    save("invoice", "rates.json", json.dumps({"vat": {"FR": 20, "DE": 19, "LU": 17}, "coupons": {
        "SAVE10": {"percent": 10}, "THIRD": {"percent": 33}, "FIVER": {"amount": "5.00", "min": "40.00"}}}, indent=1) + "\n")


def weblog(r):
    t, out = datetime(2024, 3, 9, 21, 10, 5), []
    ips = [f"10.0.0.{k}" for k in range(1, 9)]
    paths = ["/", "/", "/index.html", "/about", "/img/logo.png", "/api/items", "/api/items?page=2", "/search?q=cat&x=1", "/login", "/old"]
    for i in range(500):
        t += timedelta(seconds=r.choice([1, 2, 5, 20, 40, 90, 200, 400]) if r.random() < 0.98 else r.randint(2000, 4000))
        ip, p = r.choice(ips[:r.randint(1, 8)]), r.choice(paths)
        code = 404 if p == "/old" else 500 if r.random() < 0.02 else r.choice([200] * 12 + [304, 301, 403])
        size = "-" if code in (304, 301) else str(r.randint(120, 9000))
        line = f'{ip} - - [{t:%d/%b/%Y:%H:%M:%S} +0000] "{r.choice(["GET"] * 5 + ["POST"])} {p} HTTP/1.1" {code} {size}'
        if r.random() < 0.03:
            line = r.choice(["", "-", line[:40], line.replace(" HTTP/1.1", ""), line.replace('"', "")])
        out.append(line)
    save("weblog", "access.log", "\n".join(out) + "\n")


def cache(r):
    out = []
    for name, kind, cap in (("a", "lru", 4), ("b", "fifo", 4), ("c", "lfu", 4)):
        out.append(f"new {name} {kind} {cap}")
    keys = [f"k{i}" for i in range(9)]
    for i in range(400):
        n = r.choice("aabbcc") if r.random() < 0.98 else "z"
        k = r.choice(keys[:r.randint(2, 9)])
        out.append(r.choice([f"put {n} {k} v{i}"] * 6 + [f"get {n} {k}"] * 9 + [f"drop {n} {k}", f"keys {n}", f"stats {n}"]))
        if i == 150:
            out.append("new b fifo 1")
        if i == 250:
            out += ["new d lfu 2", "stats d", "keys d"]
    out += [f"stats {n}" for n in "abcd"]
    save("cache", "commands.txt", "\n".join(out) + "\n")


def markdown(r):
    save("markdown", "doc.md", '''# The *small* guide

This is the first paragraph. It has **bold words**, *slanted words* and `code with * and **stars**`,
and goes on
  over three lines.
## Fish & chips
Right after a heading: 3 < 4 & 5 > 2.
- one
- two has `x < y` in it
  and goes on here,
  and here
- three **is *both* things**
1. first
2. second with [a link](https://example.org/a?b=1&c=2)
10. tenth

Some text
> quoted *line*
> and another one with `a & b`

> a new quote
after the quote
---

### Code ###
```
# not a heading
if a < b && c > d:

    print("**not bold**")
```
The end of it:
```
```
- [x](y) and [**bold** link](z)

  indented, but after an empty line
----
#hashtag is no heading
#### nor is this
-no list
--
a `b` c `d` e *f* g
''')


def solved(r):
    base = [[(3 * (i % 3) + i // 3 + j) % 9 for j in range(9)] for i in range(9)]
    d = r.sample("123456789", 9)
    rows = [b * 3 + x for b in r.sample(range(3), 3) for x in r.sample(range(3), 3)]
    cols = [b * 3 + x for b in r.sample(range(3), 3) for x in r.sample(range(3), 3)]
    return [[d[base[i][j]] for j in cols] for i in rows]


def count(g, limit=2):
    """How many solutions, up to `limit`."""
    best = None
    for i in range(9):
        for j in range(9):
            if g[i][j] == ".":
                used = {*g[i], *(g[k][j] for k in range(9)), *(g[a][b] for a in range(i // 3 * 3, i // 3 * 3 + 3) for b in range(j // 3 * 3, j // 3 * 3 + 3))}
                can = [c for c in "123456789" if c not in used]
                if best is None or len(can) < len(best[2]):
                    best = (i, j, can)
                    if len(can) < 2:
                        break
        if best and len(best[2]) < 2:
            break
    if best is None:
        return 1
    n, (i, j, can) = 0, best
    for c in can:
        g[i][j] = c
        n += count(g, limit - n)
        if n >= limit:
            break
    g[i][j] = "."
    return n


def sudoku(r):
    out = []
    while len(out) < 14:                        # few givens, one solution
        g = solved(r)
        cells = [(i, j) for i in range(9) for j in range(9)]
        r.shuffle(cells)
        for i, j in cells:
            old, g[i][j] = g[i][j], "."
            if count(g) > 1:
                g[i][j] = old
        if sum(x != "." for row in g for x in row) <= 24:
            out.append("\n".join("".join(row) for row in g))
    hard = ["800000000003600000070090200050007000000045700000100030001000068008500010090000400",
            "000000010400000000020000000000050407008000300001090000300400200050100000000806000",
            "000000000000003085001020000000507000004000100090000000500000073002010000000040009",
            "600008940900006100070040000200610000000000200089002000000060005000000030800001600"]
    out += ["\n".join(h[k:k + 9].replace("0", ".") for k in range(0, 81, 9)) for h in hard]
    many = out[0].replace(next(c for c in out[0] if c in "123456789"), ".", 2)
    short = "\n".join(out[1].split("\n")[:8])
    odd = out[2].replace(".", "x", 1)
    rows = out[3].split("\n")
    k = next(j for j in range(9) if rows[0][j] == ".")
    have = next(c for c in rows[0] if c != ".")
    clash = "\n".join([rows[0][:k] + have + rows[0][k + 1:], *rows[1:]])
    g = [list(x) for x in out[4].split("\n")]                 # one more digit, which fits but leads nowhere
    none = None
    for i in range(9):
        for j in range(9):
            if g[i][j] == "." and none is None:
                used = {*g[i], *(g[k][j] for k in range(9)), *(g[a][b] for a in range(i // 3 * 3, i // 3 * 3 + 3) for b in range(j // 3 * 3, j // 3 * 3 + 3))}
                for c in "123456789":
                    if c not in used:
                        g[i][j] = c
                        if count(g) == 0:
                            none = "\n".join("".join(x) for x in g)
                            break
                        g[i][j] = "."
    out[5:5] = [many, short, none]
    out[12:12] = [odd, clash]
    save("sudoku", "puzzles.txt", "\n\n".join(out) + "\n")


def routes(r):
    names = "Oslo Bern Cork Dax Evora Faro Gent Hull Ivry Jena Kiel Lund Metz".split()
    save("routes", "cities.txt", "\n".join(f"{n} {r.randint(0, 900)} {r.randint(0, 700)}" for n in names) + "\n")


def interp(r):
    save("interp", "program.txt", '''# numbers
x = 7
y = -x + 2 * (3 - 10) / 4
print x, y, x % 4, -x % 4, -7 / 2
print 1 + 2 < 4, 3 == 3 and 2 > 5, 0 or 2, 1 and 0 or 5 != 4

print fib(21), gcd(1071, 462)
def fib(n)
  if n < 2
    return n
  end
  return fib(n - 1) + fib(n - 2)
end

def gcd(a, b)
  while b != 0
    t = a % b
    a = b
    b = t
  end
  return a
end

def show(n)
  print n
end
print show(3) + 1
show(y - -2)

# primes
n = 2
found = 0
last = 0
while found < 400
  d = 2
  prime = 1
  while d * d <= n and prime
    if n % d == 0
      prime = 0
    else
      d = d + 1
    end
  end
  if prime
    found = found + 1
    last = n
    if found % 100 == 0
      print found, last
    end
  end
  n = n + 1
end

def collatz(n)
  steps = 0
  while n != 1
    if n % 2 == 0
      n = n / 2
    else
      n = 3 * n + 1
    end
    steps = steps + 1
  end
  return steps
end
best = 0
at = 0
i = 1
while i < 3000
  c = collatz(i)
  if c > best
    best = c
    at = i
  end
  i = i + 1
end
print best, at
def power(b, e)
  if e == 0
    return 1
  end
  h = power(b, e / 2)
  if e % 2
    return h * h * b
  end
  return h * h
end
print power(3, 60), power(2, 10) % 1000

def ack(m, n)
  if m == 0
    return n + 1
  end
  if n == 0
    return ack(m - 1, 1)
  end
  return ack(m - 1, ack(m, n - 1))
end
print ack(2, 6)

def early(n)
  while 1
    if n > 10
      return n
    end
    n = n + 3
  end
end
print early(1)
x = 0
if x and 1 / x
  print 1
else
  print 2
end
def look(a)
  b = a * 2

  return b + x
end
print 5
print look(3)
print 6
''')


def schema(r):
    d = {"type": "object", "fields": {
        "id": {"type": "string", "pattern": "[A-Z]{2}-\\d{3}"},
        "age": {"type": "integer", "min": 18, "max": 99},
        "score": {"type": "number", "min": 0, "max": 1.5, "optional": True},
        "state": {"type": "string", "pattern": "[a-z]+", "enum": ["new", "open", "done"]},
        "tags": {"type": "list", "items": {"type": "string", "pattern": "\\w{2,8}"}, "maxItems": 3},
        "home": {"type": "object", "optional": True, "fields": {
            "street": {"type": "string"}, "no": {"type": "integer", "min": 1}, "old": {"type": "boolean", "optional": True}}},
        "parts": {"type": "list", "optional": True, "items": {"type": "object", "fields": {
            "name": {"type": "string"}, "weight": {"type": "number", "min": 0.5, "max": 20}}}}}}
    out = []
    for i in range(60):
        o = {"id": f"AB-{i:03}", "age": r.randint(18, 99), "state": r.choice(["new", "open", "done"]), "tags": r.sample(["red", "big", "old", "fast"], r.randint(0, 3))}
        if r.random() < 0.5:
            o["score"] = r.choice([0, 1, 0.5, 1.5])
        if r.random() < 0.4:
            o["home"] = {"street": "Elm", "no": r.randint(1, 80)}
        if r.random() < 0.4:
            o["parts"] = [{"name": r.choice(["nut", "bolt"]), "weight": r.choice([0.5, 2, 20])} for _ in range(r.randint(1, 3))]
        for _ in range(r.choice([0, 0, 1, 1, 2, 3])):
            k = r.choice(["id", "age", "score", "state", "tags", "home", "parts", "extra"])
            if k == "id":
                o["id"] = r.choice(["ab-001", "AB-12", "AB-1234", None, "XAB-123"])
            elif k == "age":
                o["age"] = r.choice([17, 100, 30.0, "30", True, None])
            elif k == "score":
                o["score"] = r.choice([-0.5, 2, True, "1", None])
            elif k == "state":
                o["state"] = r.choice(["closed", "NEW", "", 3])
            elif k == "tags":
                o["tags"] = r.choice([["a", "red", 5], ["x y", "good", "fine", "much too long"], "red", {}])
            elif k == "home":
                o["home"] = r.choice([{"street": "Oak"}, {"street": 5, "no": 0, "old": "yes"}, [], {"no": 3, "street": "Elm", "zip": 1}])
            elif k == "parts":
                o["parts"] = r.choice([[{"name": "nut"}], [{"weight": 0.1, "name": None}, {"name": "cog", "weight": 25}], [3, {"name": "x", "weight": "1", "size": 2}]])
            else:
                o["note"] = "hi"
        if r.random() < 0.06:
            o.pop(r.choice(["id", "age", "state", "tags"]))
        out.append(o)
    out[20] = None
    out[41] = ["x"]
    save("schema", "schema.json", json.dumps(d, indent=1) + "\n")
    save("schema", "records.json", "[\n" + ",\n".join(json.dumps(o) for o in out) + "\n]\n")


def diffcsv(r):
    rows = {}
    for k in r.sample(range(1, 140), 60):
        rows[k] = {"id": str(k), "name": r.choice(["Pen", "Cup, large", 'The "best" bag', "Ink", "Box"]), "price": f"{r.randint(100, 900) / 100}",
                   "stock": str(r.randint(0, 50)), "maker": r.choice(["Acme", "Brio", ""]), "old_code": f"x{k}"}
    new = {}
    for k, x in rows.items():
        if r.random() < 0.08:
            continue
        y = {**x, "shelf": f"s{k % 7}"}
        if r.random() < 0.25:
            y["price"] = r.choice([f"{float(x['price']) + r.choice([-0.5, 0.25, 1.1]):.2f}", f"{float(x['price']):.3f}", "n/a"])
        if r.random() < 0.2:
            y["stock"] = r.choice([str(int(x["stock"]) + 5), "0" + x["stock"], "", " " + x["stock"]])
        if r.random() < 0.15:
            y["maker"] = r.choice(["Acme ", "Brio", "Cora, Inc.", ""])
        if r.random() < 0.1:
            y["name"] = "Pen"
        new[k] = y
    for k in (150, 7001, 141):
        new[k] = {"id": str(k), "name": "New", "price": "1", "stock": "1", "maker": "", "shelf": "s0"}

    def text(cols, xs):
        f = io.StringIO()
        w = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(xs)
        return f.getvalue()

    a, b = list(rows.values()), list(new.values())
    r.shuffle(b)
    save("diffcsv", "old.csv", text(["id", "name", "price", "stock", "maker", "old_code"], a))
    save("diffcsv", "new.csv", text(["name", "id", "shelf", "stock", "price", "maker"], b))


def agenda(r):
    save("agenda", "events.txt", """# work
2024-02-19 09:30 15 workdays:12 Standup
2024-01-31 14:00 60 monthly:6 Board meeting

2024-02-26 10:00 90 weekly:3 Planning
2024-02-27 10:30 45 once Call with Ann
2024-02-29 16:00 120 monthly:2 Leap day party
# home
2024-02-24 07:00 30 daily:20 Run
2024-03-02 22:30 180 once Night train to Rome
2024-03-03 01:00 45 once Snack on the train
2024-02-28 12:00 60 once Lunch with Bo
2024-02-28 12:00 30 once Dentist
2024-02-28 12:30 0 once Pill
2024-03-01 09:40 20 weekly:4 Water the plants
2024-03-08 18:00 360 once Concert
2024-03-09 00:00 60 once Taxi home
2024-03-10 23:30 90 once Pack for the trip
2023-12-10 11:00 60 monthly:4 Visit aunt
2024-03-11 07:15 60 once Flight
2024-03-05 13:00 50 workdays:4 English
2024-02-26 13:20 40 weekly:1 Yoga
""")


if __name__ == "__main__":
    for i, f in enumerate((invoice, weblog, cache, markdown, sudoku, routes, interp, schema, diffcsv, agenda)):
        f(random.Random(700 + i))
