import csv
from decimal import Decimal, InvalidOperation


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = [row for row in csv.reader(f) if any(cell.strip() for cell in row)]
    header = [h.strip() for h in rows[0]]
    records = {}
    for row in rows[1:]:
        rec = {}
        for name, value in zip(header, row):
            rec[name] = value.strip()
        records[int(rec["id"])] = rec
    return header, records


def num(text):
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def same_value(a, b):
    if a == b:
        return True
    x, y = num(a), num(b)
    return x is not None and y is not None and x == y


old_cols, old = read("old.csv")
new_cols, new = read("new.csv")

added = [c for c in new_cols if c not in old_cols]
removed = [c for c in old_cols if c not in new_cols]
shared = [c for c in old_cols if c in new_cols]
value_cols = [c for c in shared if c != "id"]

out = []
out.append("columns added: " + (", ".join(added) if added else "none"))
out.append("columns removed: " + (", ".join(removed) if removed else "none"))

only_old = sorted(set(old) - set(new))
only_new = sorted(set(new) - set(old))
both = sorted(set(old) & set(new))

for i in only_old:
    out.append(f"- {i}")
for i in only_new:
    out.append(f"+ {i}")

same = 0
changed_count = {c: 0 for c in value_cols}
numeric_diffs = {c: [] for c in value_cols}

for i in both:
    o = old[i]
    nw = new[i]
    diffs = []
    for c in value_cols:
        ov = o.get(c, "")
        nv = nw.get(c, "")
        if same_value(ov, nv):
            continue
        diffs.append(f"{c} {ov or '(empty)'} -> {nv or '(empty)'}")
        changed_count[c] += 1
        a, b = num(ov), num(nv)
        if a is not None and b is not None:
            numeric_diffs[c].append(b - a)
    if diffs:
        out.append(f"* {i}: " + "; ".join(diffs))
    else:
        same += 1

out.append(f"same {same}")

for c in value_cols:
    line = f"{c} changed {changed_count[c]}"
    diffs = numeric_diffs[c]
    if diffs:
        mean = float(sum(diffs) / len(diffs))
        line += f" mean {mean:+.2f}"
    out.append(line)

print("\n".join(out))
