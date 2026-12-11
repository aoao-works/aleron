from collections import deque
from decimal import Decimal

lots = {}
bought = set()
profit = {}
refused = 0

with open('moves.csv') as f:
    rows = f.read().splitlines()[1:]

for line in rows:
    if not line.strip():
        continue
    item, kind, qty, price = [x.strip() for x in line.split(',')]
    qty = int(qty)
    price = Decimal(price)
    if item not in lots:
        lots[item] = deque()
        profit[item] = Decimal(0)
    if kind == 'buy':
        bought.add(item)
        lots[item].append([qty, price])
    else:
        have = sum(lot[0] for lot in lots[item])
        if qty > have:
            refused += 1
            continue
        rem = qty
        while rem > 0:
            lot = lots[item][0]
            take = min(rem, lot[0])
            profit[item] += take * (price - lot[1])
            lot[0] -= take
            rem -= take
            if lot[0] == 0:
                lots[item].popleft()

out = []
for item in sorted(bought):
    left = sum(lot[0] for lot in lots[item])
    out.append(f"{item:<8}{left:>5}" + f"{profit[item]:.2f}".rjust(10))
out.append(f"refused {refused}")
best = max(sorted(bought), key=lambda i: profit[i])
out.append(f"best {best}")
print("\n".join(out))
