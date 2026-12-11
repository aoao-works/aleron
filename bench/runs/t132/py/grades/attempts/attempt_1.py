import math
from fractions import Fraction


def fmt_fixed(value, digits):
    """Format an exact Fraction with `digits` decimals, rounding half up."""
    neg = value < 0
    scaled = abs(value) * 10 ** digits
    n = math.floor(scaled + Fraction(1, 2))
    s = str(n).rjust(digits + 1, "0")
    text = s[:-digits] + "." + s[-digits:]
    if neg and n != 0:
        text = "-" + text
    return text


def main():
    with open("grades.csv", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    all_names = set()
    scores = {}
    all_scores = []
    for line in lines[1:]:  # first line is the header
        parts = line.split(",")
        if len(parts) != 2:
            continue
        name, text = parts[0].strip(), parts[1].strip()
        all_names.add(name)
        if text == "absent":
            continue
        value = Fraction(text)
        scores.setdefault(name, []).append(value)
        all_scores.append(value)

    entries = []
    for name, vals in scores.items():
        avg = sum(vals) / len(vals)
        entries.append((avg, name, max(vals), len(vals)))
    entries.sort(key=lambda e: (-e[0], e[1]))

    rows = []
    prev_avg = None
    rank = 0
    for index, (avg, name, best, n) in enumerate(entries, 1):
        if avg != prev_avg:
            rank = index
            prev_avg = avg
        rows.append([
            str(rank),
            name,
            fmt_fixed(avg, 2),
            fmt_fixed(best, 1),
            str(n),
        ])

    header = ["rank", "name", "avg", "best", "n"]
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def render(cells):
        out = []
        for i, cell in enumerate(cells):
            if i == 1:
                out.append(cell.ljust(widths[i]))
            else:
                out.append(cell.rjust(widths[i]))
        return "  ".join(out).rstrip()

    print(render(header))
    for row in rows:
        print(render(row))

    all_scores.sort()
    k = len(all_scores)
    if k % 2 == 1:
        median = all_scores[k // 2]
    else:
        median = (all_scores[k // 2 - 1] + all_scores[k // 2]) / 2
    print(f"median={fmt_fixed(median, 2)}")

    absent = sorted(all_names - set(scores))
    print(f"absent only: {', '.join(absent)}")


main()
