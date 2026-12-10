import csv


def load(p):
    with open(p, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        rows = {int(x["id"]): x for x in r}
        return r.fieldnames, rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


oc, old = load("old.csv")
nc, new = load("new.csv")
print("columns added: " + (", ".join(c for c in nc if c not in oc) or "none"))
print("columns removed: " + (", ".join(c for c in oc if c not in nc) or "none"))
for k in sorted(old.keys() - new.keys()):
    print(f"- {k}")
for k in sorted(new.keys() - old.keys()):
    print(f"+ {k}")
both = [c for c in oc if c in nc and c != "id"]
changed, moves, same = {c: 0 for c in both}, {c: [] for c in both}, 0
for k in sorted(old.keys() & new.keys()):
    d = []
    for c in both:
        a, b = old[k][c].strip(), new[k][c].strip()
        x, y = num(a), num(b)
        if a == b or x is not None and x == y:
            continue
        changed[c] += 1
        if x is not None and y is not None:
            moves[c].append(y - x)
        d.append(f"{c} {a or '(empty)'} -> {b or '(empty)'}")
    if d:
        print(f"* {k}: " + "; ".join(d))
    else:
        same += 1
print(f"same {same}")
for c in both:
    print(f"{c} changed {changed[c]}" + (f" mean {sum(moves[c]) / len(moves[c]):+.2f}" if moves[c] else ""))
