import statistics
from collections import defaultdict
from fractions import Fraction


def main():
    with open("grades.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()

    scores = defaultdict(list)  # name -> exact scores
    seen = set()
    all_scores = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) != 2:
            continue
        name, text = parts
        seen.add(name)
        if text == "absent":
            continue
        scores[name].append(Fraction(text))
        all_scores.append(float(text))

    entries = []
    for name, values in scores.items():
        average = sum(values) / len(values)
        entries.append((average, name, max(values), len(values)))
    entries.sort(key=lambda e: (-e[0], e[1]))

    rows = []
    previous_average = None
    rank = 0
    for index, (average, name, best, count) in enumerate(entries):
        if average != previous_average:
            rank = index + 1
            previous_average = average
        rows.append((
            str(rank),
            name,
            f"{float(average):.2f}",
            f"{float(best):.1f}",
            str(count),
        ))

    header = ("rank", "name", "avg", "best", "n")
    table = [header] + rows
    widths = [max(len(row[i]) for row in table) for i in range(5)]

    def render(row):
        cells = []
        for i, cell in enumerate(row):
            if i == 1:
                cells.append(cell.ljust(widths[i]))
            else:
                cells.append(cell.rjust(widths[i]))
        return "  ".join(cells).rstrip()

    for row in table:
        print(render(row))

    print(f"median={statistics.median(all_scores):.2f}")
    absent_only = sorted(name for name in seen if name not in scores)
    print("absent only: " + ", ".join(absent_only))


main()
