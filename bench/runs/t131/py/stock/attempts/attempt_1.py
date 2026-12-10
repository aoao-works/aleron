from collections import deque
from decimal import Decimal


def main():
    with open("moves.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()

    lots = {}  # item -> deque of [pieces, price], oldest first
    profit = {}
    bought = set()
    refused = 0

    for line in lines[1:]:
        item, kind, qty_text, price_text = line.split(",")
        qty = int(qty_text)
        price = Decimal(price_text)
        if kind == "buy":
            bought.add(item)
            lots.setdefault(item, deque()).append([qty, price])
            profit.setdefault(item, Decimal(0))
        else:
            stock_lots = lots.get(item, deque())
            stock = sum(lot[0] for lot in stock_lots)
            if qty > stock:
                refused += 1
                continue
            received = qty * price
            cost = Decimal(0)
            remaining = qty
            while remaining > 0:
                lot = stock_lots[0]
                take = min(lot[0], remaining)
                cost += take * lot[1]
                lot[0] -= take
                remaining -= take
                if lot[0] == 0:
                    stock_lots.popleft()
            profit[item] = profit.get(item, Decimal(0)) + received - cost

    items = sorted(bought)
    for item in items:
        left = sum(lot[0] for lot in lots[item])
        print(f"{item:<8}{left:>5}{profit[item]:>10.2f}")

    print(f"refused {refused}")
    best = max(items, key=lambda i: profit[i]) if items else "none"
    print(f"best {best}")


main()
