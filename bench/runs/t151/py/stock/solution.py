from collections import deque
from decimal import Decimal


def main():
    with open('moves.csv', encoding='utf-8') as f:
        lines = f.read().splitlines()

    lots = {}
    profit = {}
    refused = 0

    for line in lines[1:]:
        if not line.strip():
            continue
        item, kind, qty_text, price_text = line.split(',')
        qty = int(qty_text)
        price = Decimal(price_text)

        if kind == 'buy':
            lots.setdefault(item, deque()).append([qty, price])
            profit.setdefault(item, Decimal(0))
        else:
            queue = lots.get(item, deque())
            have = sum(lot[0] for lot in queue)
            if qty > have:
                refused += 1
                continue
            received = qty * price
            cost = Decimal(0)
            need = qty
            while need > 0:
                lot = queue[0]
                take = min(lot[0], need)
                cost += take * lot[1]
                lot[0] -= take
                need -= take
                if lot[0] == 0:
                    queue.popleft()
            profit[item] += received - cost

    items = sorted(profit)
    for item in items:
        left = sum(lot[0] for lot in lots[item])
        print(f'{item:<8}{left:>5}{profit[item]:>10.2f}')

    print(f'refused {refused}')
    best = max(items, key=lambda name: profit[name])
    print(f'best {best}')


main()
