import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def cents(value):
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def show(value):
    return str(cents(value))


with open("orders.json", encoding="utf-8") as f:
    orders = json.load(f)
with open("rates.json", encoding="utf-8") as f:
    rates = json.load(f)

vat_rates = rates.get("vat", {})
coupons = rates.get("coupons", {})

out = []
totals = defaultdict(lambda: [Decimal("0"), 0])
vat_sum = Decimal("0")

for order in orders:
    oid = order["id"]
    lines = order.get("lines") or []
    if not lines:
        out.append(f"{oid} rejected: no lines")
        continue
    if any(line["qty"] < 1 for line in lines):
        out.append(f"{oid} rejected: quantity")
        continue

    subtotal = sum((line["qty"] * Decimal(line["price"]) for line in lines), Decimal("0"))

    discount = Decimal("0")
    suffix = ""
    coupon = order.get("coupon")
    if coupon:
        rule = coupons.get(coupon)
        if rule is None:
            suffix = f" (unknown coupon {coupon})"
        elif "percent" in rule:
            discount = cents(subtotal * rule["percent"] / 100)
        elif subtotal >= Decimal(rule["min"]):
            discount = cents(Decimal(rule["amount"]))

    rate = vat_rates.get(order.get("country"), 0)
    vat = cents((subtotal - discount) * rate / 100)
    total = cents(subtotal - discount + vat)

    customer = order["customer"]
    out.append(
        f"{oid} {customer}: {show(subtotal)} - {show(discount)} + {show(vat)} = {show(total)}{suffix}"
    )
    entry = totals[customer]
    entry[0] += total
    entry[1] += 1
    vat_sum += vat

out.append("")
ranked = sorted(totals.items(), key=lambda item: (-item[1][0], item[0]))
for customer, (total_sum, count) in ranked:
    out.append(f"{customer} {show(total_sum)} ({count})")
out.append(f"vat {show(vat_sum)}")

print("\n".join(out))
