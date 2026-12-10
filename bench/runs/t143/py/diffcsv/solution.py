import csv
import re

NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)")


def read_table(path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = {}
        for fields in reader:
            if not fields or all(not x.strip() for x in fields):
                continue
            record = {}
            for name, value in zip(header, fields):
                record[name] = value.strip()
            rows[int(record["id"])] = record
    return header, rows


def as_number(text):
    if NUMBER.fullmatch(text):
        return float(text)
    return None


def same(a, b):
    if a == b:
        return True
    na, nb = as_number(a), as_number(b)
    return na is not None and nb is not None and na == nb


old_cols, old_rows = read_table("old.csv")
new_cols, new_rows = read_table("new.csv")

added = [c for c in new_cols if c not in old_cols]
removed = [c for c in old_cols if c not in new_cols]
print("columns added: " + (", ".join(added) if added else "none"))
print("columns removed: " + (", ".join(removed) if removed else "none"))

only_old = sorted(i for i in old_rows if i not in new_rows)
only_new = sorted(i for i in new_rows if i not in old_rows)
for i in only_old:
    print(f"- {i}")
for i in only_new:
    print(f"+ {i}")

common_cols = [c for c in old_cols if c in new_cols and c != "id"]

same_count = 0
changes = {c: [] for c in common_cols}  # column -> list of (old, new)
for i in sorted(i for i in old_rows if i in new_rows):
    old = old_rows[i]
    new = new_rows[i]
    diffs = []
    for c in common_cols:
        a = old.get(c, "")
        b = new.get(c, "")
        if same(a, b):
            continue
        diffs.append(f"{c} {a or '(empty)'} -> {b or '(empty)'}")
        changes[c].append((a, b))
    if diffs:
        print(f"* {i}: " + "; ".join(diffs))
    else:
        same_count += 1
print(f"same {same_count}")

for c in common_cols:
    pairs = changes[c]
    line = f"{c} changed {len(pairs)}"
    numeric = [(as_number(a), as_number(b)) for a, b in pairs]
    numeric = [(a, b) for a, b in numeric if a is not None and b is not None]
    if numeric:
        mean = sum(b - a for a, b in numeric) / len(numeric)
        line += f" mean {mean:+.2f}"
    print(line)
