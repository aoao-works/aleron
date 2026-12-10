import json
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def cents(x):
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def money(x):
    return f"{cents(x):.2f}"


with open("orders.json", encoding="utf-8") as f:
    orders = json.load(f)
with open("rates.json", encoding="utf-8") as f:
    rates = json.load(f)

vat_rates = rates.get("vat", {})
coupons = rates.get("coupons", {})

totals = {}  # customer -> [sum of totals, number of orders]
vat_sum = Decimal("0")

for order in orders:
    oid = order["id"]
    customer = order["customer"]
    items = order.get("lines") or []
    if not items:
        print(f"{oid} rejected: no lines")
        continue
    if any(int(line["qty"]) < 1 for line in items):
        print(f"{oid} rejected: quantity")
        continue

    subtotal = Decimal("0")
    for line in items:
        subtotal += int(line["qty"]) * Decimal(line["price"])
    subtotal = cents(subtotal)

    discount = Decimal("0")
    note = ""
    coupon = order.get("coupon")
    if coupon:
        rule = coupons.get(coupon)
        if rule is None:
            note = f" (unknown coupon {coupon})"
        elif "percent" in rule:
            discount = cents(subtotal * Decimal(str(rule["percent"])) / Decimal(100))
        elif "amount" in rule:
            if subtotal >= Decimal(rule["min"]):
                discount = cents(Decimal(rule["amount"]))

    base = subtotal - discount
    percent = vat_rates.get(order.get("country"), 0)
    vat = cents(base * Decimal(str(percent)) / Decimal(100))
    total = cents(base + vat)

    print(f"{oid} {customer}: {money(subtotal)} - {money(discount)} + {money(vat)} = {money(total)}{note}")

    entry = totals.setdefault(customer, [Decimal("0"), 0])
    entry[0] += total
    entry[1] += 1
    vat_sum += vat

print()
for customer, (total_sum, count) in sorted(totals.items(), key=lambda kv: (-kv[1][0], kv[0])):
    print(f"{customer} {money(total_sum)} ({count})")
print(f"vat {money(vat_sum)}")
