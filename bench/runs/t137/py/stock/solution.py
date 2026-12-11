from collections import deque
from decimal import Decimal


def main():
    with open("moves.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()

    lots = {}      # item -> deque of [qty, unit price], oldest first
    profit = {}    # item -> Decimal
    bought = set()
    refused = 0

    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) != 4:
            continue
        item, kind, qty_text, price_text = parts
        qty = int(qty_text)
        price = Decimal(price_text)

        if kind == "buy":
            bought.add(item)
            lots.setdefault(item, deque()).append([qty, price])
            profit.setdefault(item, Decimal(0))
        elif kind == "sell":
            stock = lots.get(item, deque())
            have = sum(lot[0] for lot in stock)
            if qty > have:
                refused += 1
                continue
            cost = Decimal(0)
            left = qty
            while left > 0:
                lot = stock[0]
                take = min(lot[0], left)
                cost += take * lot[1]
                lot[0] -= take
                left -= take
                if lot[0] == 0:
                    stock.popleft()
            received = qty * price
            profit[item] = profit.get(item, Decimal(0)) + (received - cost)

    for item in sorted(bought):
        left = sum(lot[0] for lot in lots[item])
        print("%-8s%5d%10s" % (item, left, format(profit[item], ".2f")))

    print("refused %d" % refused)
    best = None
    for item in sorted(bought):
        if best is None or profit[item] > profit[best]:
            best = item
    print("best %s" % best)


main()
