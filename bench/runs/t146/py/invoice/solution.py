import json
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def dec(value):
    return Decimal(str(value))


def cents(value):
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def money(value):
    return f"{cents(value):.2f}"


with open("orders.json", encoding="utf-8") as f:
    orders = json.load(f)
with open("rates.json", encoding="utf-8") as f:
    rates = json.load(f)

vat_rates = rates.get("vat", {})
coupons = rates.get("coupons", {})

out = []
totals = {}  # customer -> [sum of totals, number of orders]
vat_sum = Decimal("0")

for order in orders:
    oid = order["id"]
    customer = order["customer"]
    lines = order.get("lines") or []
    if not lines:
        out.append(f"{oid} rejected: no lines")
        continue
    if any(int(line["qty"]) < 1 for line in lines):
        out.append(f"{oid} rejected: quantity")
        continue

    subtotal = Decimal("0")
    for line in lines:
        subtotal += dec(line["price"]) * int(line["qty"])
    subtotal = cents(subtotal)

    discount = Decimal("0")
    note = ""
    coupon = order.get("coupon")
    if coupon:
        rule = coupons.get(coupon)
        if rule is None:
            note = f" (unknown coupon {coupon})"
        elif "percent" in rule:
            discount = cents(subtotal * dec(rule["percent"]) / 100)
        elif subtotal >= dec(rule["min"]):
            discount = cents(dec(rule["amount"]))

    rate = dec(vat_rates.get(order["country"], 0))
    vat = cents((subtotal - discount) * rate / 100)
    total = subtotal - discount + vat

    out.append(
        f"{oid} {customer}: {money(subtotal)} - {money(discount)} + {money(vat)} = {money(total)}{note}"
    )

    if customer not in totals:
        totals[customer] = [Decimal("0"), 0]
    totals[customer][0] += total
    totals[customer][1] += 1
    vat_sum += vat

out.append("")
for customer, (total_sum, count) in sorted(totals.items(), key=lambda kv: (-kv[1][0], kv[0])):
    out.append(f"{customer} {money(total_sum)} ({count})")
out.append(f"vat {money(vat_sum)}")

print("\n".join(out))
