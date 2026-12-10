from collections import deque


def money(cents):
    sign = "-" if cents < 0 else ""
    a = abs(cents)
    return f"{sign}{a // 100}.{a % 100:02d}"


def main():
    lots = {}
    profit = {}
    bought = set()
    refused = 0
    with open("moves.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for line in lines[1:]:
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        item, kind, qty_s, price_s = parts
        qty = int(qty_s)
        cents = round(float(price_s) * 100)
        if kind == "buy":
            lots.setdefault(item, deque()).append([qty, cents])
            profit.setdefault(item, 0)
            bought.add(item)
        else:
            dq = lots.get(item, deque())
            have = sum(q for q, _ in dq)
            if qty > have:
                refused += 1
                continue
            cost = 0
            need = qty
            while need > 0:
                lot = dq[0]
                take = min(need, lot[0])
                cost += take * lot[1]
                lot[0] -= take
                need -= take
                if lot[0] == 0:
                    dq.popleft()
            profit[item] = profit.get(item, 0) + qty * cents - cost

    out = []
    best = None
    for item in sorted(bought):
        left = sum(q for q, _ in lots[item])
        p = profit[item]
        out.append(f"{item:<8}{left:>5}{money(p):>10}")
        if best is None or p > profit[best]:
            best = item
    out.append(f"refused {refused}")
    if best is not None:
        out.append(f"best {best}")
    print("\n".join(out))


main()
