import sys


def load(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f.read().splitlines()[1:]:
            region, product, units, price = line.split(",")
            try:
                rows.append((region, product, int(units), float(price)))
            except ValueError:
                bad += 1
    return rows, bad


try:
    rows, bad = load("sales.csv")
except OSError as e:
    print(f"error: {e}")
    sys.exit(1)
totals, best = {}, {}
for region, product, units, price in rows:
    totals[region] = totals.get(region, 0.0) + units * price
    best[product] = best.get(product, 0) + units
for region, total in sorted(totals.items()):
    print(f"{region} {total:.2f}")
product, units = max(best.items(), key=lambda kv: kv[1])
print(f"best={product} units={units} bad={bad}")
