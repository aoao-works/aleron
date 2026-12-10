from fractions import Fraction
import statistics


def main():
    with open('grades.csv', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()

    scores = {}
    all_scores = []
    names = set()
    for line in lines[1:]:
        if ',' not in line:
            continue
        name, _, value = line.rpartition(',')
        names.add(name)
        value = value.strip()
        if value == 'absent':
            continue
        try:
            number = Fraction(value)
        except (ValueError, ZeroDivisionError):
            continue
        scores.setdefault(name, []).append(number)
        all_scores.append(number)

    ranked = []
    for name, values in scores.items():
        avg = sum(values, Fraction(0)) / len(values)
        ranked.append((avg, name, max(values), len(values)))
    ranked.sort(key=lambda row: (-row[0], row[1]))

    table = []
    rank = 0
    previous = None
    for index, (avg, name, best, n) in enumerate(ranked):
        if avg != previous:
            rank = index + 1
            previous = avg
        table.append([str(rank), name, f'{float(avg):.2f}', f'{float(best):.1f}', str(n)])

    headers = ['rank', 'name', 'avg', 'best', 'n']
    widths = [max(len(headers[i]), *(len(row[i]) for row in table)) if table else len(headers[i])
              for i in range(len(headers))]

    def render(cells):
        out = []
        for i, cell in enumerate(cells):
            out.append(cell.ljust(widths[i]) if i == 1 else cell.rjust(widths[i]))
        return '  '.join(out).rstrip()

    print(render(headers))
    for row in table:
        print(render(row))

    median = statistics.median(all_scores) if all_scores else 0
    print(f'median={float(median):.2f}')

    absent_only = sorted(n for n in names if n not in scores)
    print(f'absent only: {", ".join(absent_only)}'.rstrip())


main()
