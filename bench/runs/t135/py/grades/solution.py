import math
from fractions import Fraction


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def fmt(x, nd):
    neg = x < 0
    scale = 10 ** nd
    n = math.floor(abs(x) * scale + Fraction(1, 2))
    ip, fp = divmod(n, scale)
    body = f"{ip}.{fp:0{nd}d}" if nd else str(ip)
    return "-" + body if neg and n > 0 else body


def main():
    lines = read_lines("grades.csv")
    names = set()
    scores = {}
    all_scores = []
    for raw in lines[1:]:
        parts = raw.split(",")
        if len(parts) != 2:
            continue
        name, val = parts[0].strip(), parts[1].strip()
        names.add(name)
        if val == "absent":
            continue
        try:
            v = Fraction(val)
        except ValueError:
            continue
        scores.setdefault(name, []).append(v)
        all_scores.append(v)

    stats = []
    for name, lst in scores.items():
        avg = sum(lst) / len(lst)
        stats.append((avg, name, max(lst), len(lst)))
    stats.sort(key=lambda t: (-t[0], t[1]))

    rows = []
    prev_avg = None
    rank = 0
    for i, (avg, name, best, cnt) in enumerate(stats, 1):
        if avg != prev_avg:
            rank = i
            prev_avg = avg
        rows.append([str(rank), name, fmt(avg, 2), fmt(best, 1), str(cnt)])

    header = ["rank", "name", "avg", "best", "n"]
    widths = [len(h) for h in header]
    for row in rows:
        for j, cell in enumerate(row):
            widths[j] = max(widths[j], len(cell))

    def render(cells):
        out = []
        for j, cell in enumerate(cells):
            out.append(cell.ljust(widths[j]) if j == 1 else cell.rjust(widths[j]))
        return "  ".join(out).rstrip()

    print(render(header))
    for row in rows:
        print(render(row))

    s = sorted(all_scores)
    m = len(s)
    if m % 2 == 1:
        median = s[m // 2]
    else:
        median = (s[m // 2 - 1] + s[m // 2]) / 2
    print(f"median={fmt(median, 2)}")

    absent = sorted(n for n in names if n not in scores)
    print("absent only: " + ", ".join(absent))


main()
