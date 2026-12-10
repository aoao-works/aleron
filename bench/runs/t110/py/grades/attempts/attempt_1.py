import csv
import math
from fractions import Fraction


def fmt(x, places):
    """Round a Fraction half-up to `places` decimals and format it."""
    scale = 10 ** places
    neg = x < 0
    n = math.floor(abs(x) * scale + Fraction(1, 2))
    ip, fp = divmod(n, scale)
    text = str(ip) if places == 0 else f"{ip}.{fp:0{places}d}"
    if neg and n != 0:
        text = "-" + text
    return text


def main():
    scores = {}      # name -> list of Fraction scores
    order = []       # names in first-seen order
    all_scores = []  # every numeric score

    with open("grades.csv", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if len(row) < 2:
                continue
            name = row[0].strip()
            token = row[1].strip()
            if name not in scores:
                scores[name] = []
                order.append(name)
            if token.lower() == "absent" or token == "":
                continue
            value = Fraction(token)
            scores[name].append(value)
            all_scores.append(value)

    rows = []
    for name in order:
        vals = scores[name]
        if not vals:
            continue
        avg = sum(vals, Fraction(0)) / len(vals)
        rows.append((avg, name, max(vals), len(vals)))

    rows.sort(key=lambda r: (-r[0], r[1]))

    table = []
    prev_avg = None
    prev_rank = 0
    for i, (avg, name, best, n) in enumerate(rows):
        if prev_avg is not None and avg == prev_avg:
            rank = prev_rank
        else:
            rank = i + 1
        prev_avg = avg
        prev_rank = rank
        table.append((str(rank), name, fmt(avg, 2), fmt(best, 1), str(n)))

    header = ("rank", "name", "avg", "best", "n")
    cols = list(zip(*([header] + table))) if table else [(h,) for h in header]
    widths = [max(len(c) for c in col) for col in cols]

    def render(cells):
        parts = []
        for idx, (cell, w) in enumerate(zip(cells, widths)):
            if idx == 1:
                parts.append(cell.ljust(w))
            else:
                parts.append(cell.rjust(w))
        return "  ".join(parts).rstrip()

    lines = [render(header)]
    for r in table:
        lines.append(render(r))

    all_scores.sort()
    m = len(all_scores)
    if m % 2 == 1:
        median = all_scores[m // 2]
    else:
        median = (all_scores[m // 2 - 1] + all_scores[m // 2]) / 2
    lines.append(f"median={fmt(median, 2)}")

    absent_only = sorted(name for name in order if not scores[name])
    lines.append(("absent only: " + ", ".join(absent_only)).rstrip())

    print("\n".join(lines))


if __name__ == "__main__":
    main()
