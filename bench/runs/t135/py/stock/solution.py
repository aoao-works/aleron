import math
from collections import deque
from fractions import Fraction


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def fmt(x, nd):
    neg = x < 0
    scale = 10 ** nd
    n = math.floor(abs(x) * scale + Fraction(1, 2))
    ip, fp = divmod(n, scale)
    body = f"{ip}.{fp:0{nd}d}" if nd else str(ip)
    return "-" + body if neg and n > 0 else body


def main():
    lines = read_lines("moves.csv")
    lots = {}
    profit = {}
    bought = set()
    refused = 0
    for raw in lines[1:]:
        parts = raw.split(",")
        if len(parts) != 4:
            continue
        item, kind, qty_text, price_text = [p.strip() for p in parts]
        qty = int(qty_text)
        price = Fraction(price_text)
        if kind == "buy":
            bought.add(item)
            lots.setdefault(item, deque()).append([qty, price])
            profit.setdefault(item, Fraction(0))
        elif kind == "sell":
            dq = lots.setdefault(item, deque())
            stock = sum(lot[0] for lot in dq)
            if qty > stock:
                refused += 1
                continue
            cost = Fraction(0)
            rest = qty
            while rest > 0:
                lot = dq[0]
                take = min(rest, lot[0])
                cost += take * lot[1]
                lot[0] -= take
                rest -= take
                if lot[0] == 0:
                    dq.popleft()
            profit[item] = profit.get(item, Fraction(0)) + qty * price - cost

    best_item = None
    best_profit = None
    for item in sorted(bought):
        left = sum(lot[0] for lot in lots[item])
        p = profit[item]
        print(f"{item:<8}{left:>5}{fmt(p, 2):>10}")
        if best_profit is None or p > best_profit:
            best_profit = p
            best_item = item

    print(f"refused {refused}")
    print(f"best {best_item}")


main()
