import csv
from collections import deque
from decimal import Decimal


def main():
    lots = {}
    profit = {}
    refused = 0
    with open("moves.csv", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            item, kind, qty, price = [x.strip() for x in row[:4]]
            kind = kind.lower()
            qty = int(qty)
            price = Decimal(price)
            if kind == "buy":
                lots.setdefault(item, deque()).append([qty, price])
                profit.setdefault(item, Decimal(0))
            else:
                q = lots.get(item, deque())
                total = sum(lot[0] for lot in q)
                if qty > total:
                    refused += 1
                    continue
                cost = Decimal(0)
                need = qty
                while need > 0:
                    lot = q[0]
                    take = min(need, lot[0])
                    cost += take * lot[1]
                    lot[0] -= take
                    need -= take
                    if lot[0] == 0:
                        q.popleft()
                if item in profit:
                    profit[item] += qty * price - cost

    out = []
    for item in sorted(profit):
        left = sum(lot[0] for lot in lots[item])
        out.append(f"{item:<8}{left:>5}{profit[item]:>10.2f}")
    out.append(f"refused {refused}")
    if profit:
        best = max(sorted(profit), key=lambda k: profit[k])
        out.append(f"best {best}")
    print("\n".join(out))


main()
