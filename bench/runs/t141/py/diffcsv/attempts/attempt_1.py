import csv
import re
from decimal import Decimal

NUM = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)")


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if not r or all(not x.strip() for x in r):
            continue
        rec = {}
        for h, v in zip(header, r):
            rec[h] = v.strip()
        data.append(rec)
    return header, data


def is_num(s):
    return NUM.fullmatch(s) is not None


def same(a, b):
    if a == b:
        return True
    if is_num(a) and is_num(b):
        return Decimal(a) == Decimal(b)
    return False


def show(s):
    return s if s != "" else "(empty)"


def main():
    old_header, old_rows = read("old.csv")
    new_header, new_rows = read("new.csv")

    old_map = {int(r["id"]): r for r in old_rows}
    new_map = {int(r["id"]): r for r in new_rows}

    out = []
    added = [c for c in new_header if c not in old_header]
    removed = [c for c in old_header if c not in new_header]
    out.append("columns added: " + (", ".join(added) if added else "none"))
    out.append("columns removed: " + (", ".join(removed) if removed else "none"))

    only_old = sorted(set(old_map) - set(new_map))
    only_new = sorted(set(new_map) - set(old_map))
    both = sorted(set(old_map) & set(new_map))

    for i in only_old:
        out.append(f"- {i}")
    for i in only_new:
        out.append(f"+ {i}")

    common = [c for c in old_header if c in new_header and c != "id"]
    changes = {c: [] for c in common}
    same_count = 0
    for i in both:
        o = old_map[i]
        n = new_map[i]
        diffs = []
        for c in common:
            ov = o.get(c, "")
            nv = n.get(c, "")
            if not same(ov, nv):
                diffs.append(f"{c} {show(ov)} -> {show(nv)}")
                changes[c].append((ov, nv))
        if diffs:
            out.append(f"* {i}: " + "; ".join(diffs))
        else:
            same_count += 1
    out.append(f"same {same_count}")

    for c in common:
        ch = changes[c]
        line = f"{c} changed {len(ch)}"
        numeric = [(Decimal(a), Decimal(b)) for a, b in ch if is_num(a) and is_num(b)]
        if numeric:
            mean = sum(b - a for a, b in numeric) / len(numeric)
            line += f" mean {float(mean):+.2f}"
        out.append(line)

    print("\n".join(out))


main()
