from fractions import Fraction


def fixed(q, digits):
    # Fraction (>= 0) rounded half up to the given number of decimals
    scale = 10 ** digits
    x = q * scale + Fraction(1, 2)
    n = x.numerator // x.denominator
    return "%d.%0*d" % (n // scale, digits, n % scale)


def main():
    with open("grades.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()

    scores = {}      # name -> list of Fraction scores
    all_names = set()
    all_scores = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) != 2:
            continue
        name, text = parts
        all_names.add(name)
        if text == "absent":
            continue
        try:
            value = Fraction(text)
        except (ValueError, ZeroDivisionError):
            continue
        scores.setdefault(name, []).append(value)
        all_scores.append(value)

    stats = []
    for name, vals in scores.items():
        avg = sum(vals) / len(vals)
        stats.append((avg, name, max(vals), len(vals)))
    stats.sort(key=lambda s: (-s[0], s[1]))

    table = []
    prev_avg = None
    prev_rank = 0
    for i, (avg, name, best, n) in enumerate(stats):
        if i == 0 or avg != prev_avg:
            rank = i + 1
        else:
            rank = prev_rank
        prev_avg = avg
        prev_rank = rank
        table.append((str(rank), name, fixed(avg, 2), fixed(best, 1), str(n)))

    header = ("rank", "name", "avg", "best", "n")
    widths = [len(h) for h in header]
    for row in table:
        for k, cell in enumerate(row):
            widths[k] = max(widths[k], len(cell))

    def line_of(cells):
        out = []
        for k, cell in enumerate(cells):
            if k == 1:
                out.append(cell.ljust(widths[k]))
            else:
                out.append(cell.rjust(widths[k]))
        return "  ".join(out)

    print(line_of(header))
    for row in table:
        print(line_of(row))

    all_scores.sort()
    m = len(all_scores)
    if m % 2 == 1:
        median = all_scores[m // 2]
    else:
        median = (all_scores[m // 2 - 1] + all_scores[m // 2]) / 2
    print("median=%s" % fixed(median, 2))

    absent_only = sorted(name for name in all_names if name not in scores)
    print("absent only: %s" % ", ".join(absent_only))


main()
