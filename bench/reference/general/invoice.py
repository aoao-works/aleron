import json
from decimal import ROUND_HALF_UP, Decimal


def cents(x):
    return x.quantize(Decimal("0.01"), ROUND_HALF_UP)


orders = json.load(open("orders.json", encoding="utf-8"))
rates = json.load(open("rates.json", encoding="utf-8"))
sums, counts, vat_sum = {}, {}, Decimal(0)
for o in orders:
    if not o["lines"]:
        print(f"{o['id']} rejected: no lines")
        continue
    if any(x["qty"] < 1 for x in o["lines"]):
        print(f"{o['id']} rejected: quantity")
        continue
    sub = sum((x["qty"] * Decimal(x["price"]) for x in o["lines"]), Decimal(0))
    name, note, off = o.get("coupon"), "", Decimal(0)
    if name is not None:
        c = rates["coupons"].get(name)
        if c is None:
            note = f" (unknown coupon {name})"
        elif "percent" in c:
            off = cents(sub * c["percent"] / 100)
        elif sub >= Decimal(c["min"]):
            off = Decimal(c["amount"])
    vat = cents((sub - off) * rates["vat"].get(o["country"], 0) / 100)
    total = sub - off + vat
    print(f"{o['id']} {o['customer']}: {sub:.2f} - {off:.2f} + {vat:.2f} = {total:.2f}{note}")
    sums[o["customer"]] = sums.get(o["customer"], Decimal(0)) + total
    counts[o["customer"]] = counts.get(o["customer"], 0) + 1
    vat_sum += vat
print()
for n in sorted(sums, key=lambda n: (-sums[n], n)):
    print(f"{n} {sums[n]:.2f} ({counts[n]})")
print(f"vat {vat_sum:.2f}")
