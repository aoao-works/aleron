import csv
import re
from decimal import Decimal

NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)$")


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for row in rows[1:]:
        if not row:
            continue
        record = {}
        for index, name in enumerate(header):
            record[name] = row[index].strip() if index < len(row) else ""
        data.append(record)
    return header, data


def same(a, b):
    if a == b:
        return True
    if NUMBER.match(a) and NUMBER.match(b):
        return Decimal(a) == Decimal(b)
    return False


def show(value):
    return value if value != "" else "(empty)"


old_cols, old_rows = read("old.csv")
new_cols, new_rows = read("new.csv")
old = {int(r["id"]): r for r in old_rows}
new = {int(r["id"]): r for r in new_rows}

added = [c for c in new_cols if c not in old_cols]
removed = [c for c in old_cols if c not in new_cols]
print("columns added: " + (", ".join(added) if added else "none"))
print("columns removed: " + (", ".join(removed) if removed else "none"))

only_old = sorted(set(old) - set(new))
only_new = sorted(set(new) - set(old))
for i in only_old:
    print(f"- {i}")
for i in only_new:
    print(f"+ {i}")

common = [c for c in old_cols if c in new_cols and c != "id"]
both = sorted(set(old) & set(new))
changes = {c: [] for c in common}
same_count = 0
for i in both:
    diffs = []
    for c in common:
        ov = old[i].get(c, "")
        nv = new[i].get(c, "")
        if not same(ov, nv):
            diffs.append(f"{c} {show(ov)} -> {show(nv)}")
            changes[c].append((ov, nv))
    if diffs:
        print(f"* {i}: " + "; ".join(diffs))
    else:
        same_count += 1
print(f"same {same_count}")

for c in common:
    pairs = changes[c]
    line = f"{c} changed {len(pairs)}"
    numeric = [Decimal(nv) - Decimal(ov) for ov, nv in pairs if NUMBER.match(ov) and NUMBER.match(nv)]
    if numeric:
        mean = float(sum(numeric)) / len(numeric)
        line += f" mean {mean:+.2f}"
    print(line)
