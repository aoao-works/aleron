import csv
from fractions import Fraction


def format_row(row, widths):
    cells = []
    for i, cell in enumerate(row):
        if i == 1:
            cells.append(cell.ljust(widths[i]))
        else:
            cells.append(cell.rjust(widths[i]))
    return '  '.join(cells).rstrip()


def main():
    with open('grades.csv', encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))

    scores_by_name = {}
    for row in rows[1:]:
        if not row or not ''.join(row).strip():
            continue
        name, score = row[0].strip(), row[1].strip()
        scores = scores_by_name.setdefault(name, [])
        if score != 'absent':
            scores.append(Fraction(score))

    ranked = []
    absent = []
    all_scores = []
    for name, scores in scores_by_name.items():
        if scores:
            average = sum(scores) / len(scores)
            ranked.append((average, name, max(scores), len(scores)))
            all_scores.extend(scores)
        else:
            absent.append(name)

    ranked.sort(key=lambda item: (-item[0], item[1]))

    table = []
    rank = 0
    previous = None
    for position, (average, name, best, count) in enumerate(ranked, start=1):
        if average != previous:
            rank = position
            previous = average
        table.append((str(rank), name, f'{float(average):.2f}', f'{float(best):.1f}', str(count)))

    headers = ('rank', 'name', 'avg', 'best', 'n')
    all_rows = [headers] + table
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(headers))]

    print(format_row(headers, widths))
    for row in table:
        print(format_row(row, widths))

    all_scores.sort()
    n = len(all_scores)
    if n % 2 == 1:
        median = all_scores[n // 2]
    else:
        median = (all_scores[n // 2 - 1] + all_scores[n // 2]) / 2
    print(f'median={float(median):.2f}')
    print('absent only: ' + ', '.join(sorted(absent)))


main()
