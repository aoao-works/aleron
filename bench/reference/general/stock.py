from collections import deque
lots, profit, refused = {}, {}, 0
for line in open("moves.csv").read().splitlines()[1:]:
    item, kind, qty, price = line.split(",")
    qty, price = int(qty), float(price)
    if kind == "buy":
        lots.setdefault(item, deque()).append([qty, price])
        profit.setdefault(item, 0.0)
        continue
    if sum(q for q, _ in lots.get(item, ())) < qty:
        refused += 1
        continue
    while qty:
        lot = lots[item][0]
        n = min(qty, lot[0])
        profit[item] += n * (price - lot[1])
        lot[0] -= n
        qty -= n
        if lot[0] == 0:
            lots[item].popleft()
for item in sorted(profit):
    print(f"{item:<8}{sum(q for q, _ in lots[item]):>5}{profit[item]:>10.2f}")
print("refused", refused)
print("best", max(sorted(profit), key=profit.get))
