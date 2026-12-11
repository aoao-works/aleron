import csv
import re
from decimal import Decimal

NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)")


def read_table(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    table = []
    for row in rows[1:]:
        if not row or all(cell.strip() == "" for cell in row):
            continue
        table.append({header[i]: (row[i] if i < len(row) else "") for i in range(len(header))})
    return header, table


def is_number(text):
    return NUMBER.fullmatch(text) is not None


def same(a, b):
    if a == b:
        return True
    if is_number(a) and is_number(b):
        return Decimal(a) == Decimal(b)
    return False


def show(text):
    return text if text != "" else "(empty)"


old_cols, old_rows = read_table("old.csv")
new_cols, new_rows = read_table("new.csv")

added = [c for c in new_cols if c not in old_cols]
removed = [c for c in old_cols if c not in new_cols]
common = [c for c in old_cols if c in new_cols and c != "id"]

print("columns added: " + (", ".join(added) if added else "none"))
print("columns removed: " + (", ".join(removed) if removed else "none"))

old_by_id = {int(r["id"].strip()): r for r in old_rows}
new_by_id = {int(r["id"].strip()): r for r in new_rows}

for oid in sorted(old_by_id):
    if oid not in new_by_id:
        print(f"- {oid}")
for nid in sorted(new_by_id):
    if nid not in old_by_id:
        print(f"+ {nid}")

same_count = 0
changed_count = {c: 0 for c in common}
changed_numbers = {c: [] for c in common}

for oid in sorted(set(old_by_id) & set(new_by_id)):
    old_row = old_by_id[oid]
    new_row = new_by_id[oid]
    parts = []
    for col in common:
        a = old_row[col].strip()
        b = new_row[col].strip()
        if same(a, b):
            continue
        changed_count[col] += 1
        if is_number(a) and is_number(b):
            changed_numbers[col].append(Decimal(b) - Decimal(a))
        parts.append(f"{col} {show(a)} -> {show(b)}")
    if parts:
        print(f"* {oid}: " + "; ".join(parts))
    else:
        same_count += 1

print(f"same {same_count}")
for col in common:
    line = f"{col} changed {changed_count[col]}"
    diffs = changed_numbers[col]
    if diffs:
        mean = sum(diffs) / len(diffs)
        line += f" mean {float(mean):+.2f}"
    print(line)
