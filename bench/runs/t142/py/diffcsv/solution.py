import csv
import re
from decimal import Decimal

NUM = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)$")


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    recs = {}
    for r in rows[1:]:
        if not r or all(not x.strip() for x in r):
            continue
        d = {}
        for h, v in zip(header, r):
            d[h] = v.strip()
        recs[int(d["id"])] = d
    return header, recs


def same(a, b):
    if a == b:
        return True
    if NUM.match(a) and NUM.match(b):
        return Decimal(a) == Decimal(b)
    return False


def shown(v):
    return v if v != "" else "(empty)"


def main():
    old_h, old = read("old.csv")
    new_h, new = read("new.csv")

    added = [h for h in new_h if h not in old_h]
    removed = [h for h in old_h if h not in new_h]
    common = [h for h in old_h if h in new_h and h != "id"]

    out = []
    out.append("columns added: " + (", ".join(added) if added else "none"))
    out.append("columns removed: " + (", ".join(removed) if removed else "none"))

    only_old = sorted(i for i in old if i not in new)
    only_new = sorted(i for i in new if i not in old)
    for i in only_old:
        out.append("- %d" % i)
    for i in only_new:
        out.append("+ %d" % i)

    both = sorted(i for i in old if i in new)
    same_count = 0
    changed = {h: 0 for h in common}
    num_changes = {h: [] for h in common}
    for i in both:
        a = old[i]
        b = new[i]
        diffs = []
        for h in common:
            va = a.get(h, "")
            vb = b.get(h, "")
            if same(va, vb):
                continue
            diffs.append("%s %s -> %s" % (h, shown(va), shown(vb)))
            changed[h] += 1
            if NUM.match(va) and NUM.match(vb):
                num_changes[h].append(Decimal(vb) - Decimal(va))
        if diffs:
            out.append("* %d: %s" % (i, "; ".join(diffs)))
        else:
            same_count += 1

    out.append("same %d" % same_count)
    for h in common:
        line = "%s changed %d" % (h, changed[h])
        if num_changes[h]:
            mean = sum(num_changes[h]) / len(num_changes[h])
            line += " mean %+.2f" % float(mean)
        out.append(line)

    print("\n".join(out))


main()
