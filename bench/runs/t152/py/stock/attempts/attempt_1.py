from collections import deque
from fractions import Fraction


def main():
    with open('moves.csv', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()

    lots = {}       # item -> deque of [pieces, unit price], oldest first
    profit = {}     # item -> total profit (Fraction)
    bought = set()
    refused = 0

    for line in lines[1:]:
        item, kind, qty_text, price_text = line.split(',')
        qty = int(qty_text)
        price = Fraction(price_text)

        if kind == 'buy':
            bought.add(item)
            lots.setdefault(item, deque()).append([qty, price])
            profit.setdefault(item, Fraction(0))
        elif kind == 'sell':
            stock = lots.get(item, deque())
            held = sum(pieces for pieces, _ in stock)
            if qty > held:
                refused += 1
                continue
            received = qty * price
            cost = Fraction(0)
            remaining = qty
            while remaining > 0:
                lot = stock[0]
                take = min(lot[0], remaining)
                cost += take * lot[1]
                lot[0] -= take
                remaining -= take
                if lot[0] == 0:
                    stock.popleft()
            profit[item] = profit.get(item, Fraction(0)) + received - cost

    for item in sorted(bought):
        left = sum(pieces for pieces, _ in lots[item])
        print(f'{item:<8}{left:>5}{float(profit[item]):>10.2f}')

    print(f'refused {refused}')
    best = max(sorted(bought), key=lambda i: profit[i])
    print(f'best {best}')


main()
