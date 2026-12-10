import csv
from collections import deque
from decimal import Decimal

lots = {}    # item -> deque of [qty, unit price]
stock = {}   # item -> pieces in stock
profit = {}  # item -> total profit
bought = set()
refused = 0

with open("moves.csv") as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        if len(row) < 4:
            continue
        item = row[0].strip()
        kind = row[1].strip()
        qty = int(row[2])
        price = Decimal(row[3].strip())
        lots.setdefault(item, deque())
        stock.setdefault(item, 0)
        profit.setdefault(item, Decimal(0))
        if kind == "buy":
            lots[item].append([qty, price])
            stock[item] += qty
            bought.add(item)
        else:
            if qty > stock[item]:
                refused += 1
                continue
            rem = qty
            cost = Decimal(0)
            q = lots[item]
            while rem > 0:
                lot = q[0]
                take = min(rem, lot[0])
                cost += take * lot[1]
                lot[0] -= take
                rem -= take
                if lot[0] == 0:
                    q.popleft()
            stock[item] -= qty
            profit[item] += qty * price - cost

out = []
for item in sorted(bought):
    out.append(f"{item:<8}{stock[item]:>5}{profit[item]:>10.2f}")
out.append(f"refused {refused}")
best = sorted(bought, key=lambda x: (-profit[x], x))[0]
out.append(f"best {best}")
print("\n".join(out))
