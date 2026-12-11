import math
from collections import deque
from fractions import Fraction


def fmt_fixed(value, digits):
    """Format an exact Fraction with `digits` decimals, rounding half up."""
    neg = value < 0
    scaled = abs(value) * 10 ** digits
    n = math.floor(scaled + Fraction(1, 2))
    s = str(n).rjust(digits + 1, "0")
    text = s[:-digits] + "." + s[-digits:]
    if neg and n != 0:
        text = "-" + text
    return text


def main():
    with open("moves.csv", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    lots = {}      # item -> deque of [qty, price], oldest first
    profit = {}    # item -> Fraction
    bought = []    # items ever bought, in first-buy order
    refused = 0

    for line in lines[1:]:  # first line is the header
        parts = line.split(",")
        if len(parts) != 4:
            continue
        item, kind, qty_text, price_text = [p.strip() for p in parts]
        qty = int(qty_text)
        price = Fraction(price_text)

        if kind == "buy":
            if item not in lots:
                lots[item] = deque()
                profit[item] = Fraction(0)
                bought.append(item)
            lots[item].append([qty, price])
        elif kind == "sell":
            dq = lots.get(item, deque())
            have = sum(lot[0] for lot in dq)
            if qty > have:
                refused += 1
                continue
            if item not in profit:
                continue
            received = qty * price
            cost = Fraction(0)
            remaining = qty
            while remaining > 0:
                lot = dq[0]
                take = min(lot[0], remaining)
                cost += take * lot[1]
                lot[0] -= take
                remaining -= take
                if lot[0] == 0:
                    dq.popleft()
            profit[item] += received - cost

    for item in sorted(bought):
        left = sum(lot[0] for lot in lots[item])
        money = fmt_fixed(profit[item], 2)
        print(f"{item:<8}{left:>5}{money:>10}")

    print(f"refused {refused}")
    best = max(sorted(bought), key=lambda it: profit[it])
    print(f"best {best}")


main()
