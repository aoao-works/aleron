import csv
from collections import deque
from decimal import Decimal


def to_cents(text):
    return int((Decimal(text.strip()) * 100).to_integral_value())


def money(cents):
    sign = "-" if cents < 0 else ""
    a = abs(cents)
    return f"{sign}{a // 100}.{a % 100:02d}"


def main():
    lots = {}      # item -> deque of [qty, unit cost in cents]
    profit = {}    # item -> total profit in cents
    bought = set() # items that were ever bought
    refused = 0

    with open("moves.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if not row or all(not c.strip() for c in row):
                continue
            item, kind, qty_text, price_text = (c.strip() for c in row[:4])
            qty = int(qty_text)
            price = to_cents(price_text)
            if item not in lots:
                lots[item] = deque()
                profit[item] = 0
            if kind == "buy":
                bought.add(item)
                lots[item].append([qty, price])
            elif kind == "sell":
                stock = sum(q for q, _ in lots[item])
                if qty > stock:
                    refused += 1
                    continue
                remaining = qty
                gain = 0
                queue = lots[item]
                while remaining > 0:
                    lot = queue[0]
                    take = min(lot[0], remaining)
                    gain += take * (price - lot[1])
                    lot[0] -= take
                    remaining -= take
                    if lot[0] == 0:
                        queue.popleft()
                profit[item] += gain

    items = sorted(bought)
    for item in items:
        left = sum(q for q, _ in lots[item])
        print(f"{item:<8}{left:>5}{money(profit[item]):>10}")
    print(f"refused {refused}")
    if items:
        best = items[0]
        for item in items[1:]:
            if profit[item] > profit[best]:
                best = item
        print(f"best {best}")


if __name__ == "__main__":
    main()
