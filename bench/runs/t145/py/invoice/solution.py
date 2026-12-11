import json
from collections import defaultdict
from decimal import Decimal


def cents(text):
    return int(Decimal(text) * 100)


def money(c):
    return f"{c // 100}.{c % 100:02d}"


with open("rates.json", encoding="utf-8") as f:
    rates = json.load(f)
with open("orders.json", encoding="utf-8") as f:
    orders = json.load(f)

out = []
per_customer = defaultdict(lambda: [0, 0])  # customer -> [sum of totals, count]
vat_sum = 0

for order in orders:
    oid = order["id"]
    lines = order.get("lines") or []
    if not lines:
        out.append(f"{oid} rejected: no lines")
        continue
    if any(line["qty"] < 1 for line in lines):
        out.append(f"{oid} rejected: quantity")
        continue

    subtotal = sum(line["qty"] * cents(line["price"]) for line in lines)
    discount = 0
    suffix = ""
    coupon = order.get("coupon")
    if coupon:
        rule = rates["coupons"].get(coupon)
        if rule is None:
            suffix = f" (unknown coupon {coupon})"
        elif "percent" in rule:
            discount = (subtotal * rule["percent"] + 50) // 100
        elif subtotal >= cents(rule["min"]):
            discount = cents(rule["amount"])

    base = subtotal - discount
    rate = rates["vat"].get(order["country"], 0)
    vat = (base * rate + 50) // 100
    total = base + vat
    vat_sum += vat

    customer = order["customer"]
    per_customer[customer][0] += total
    per_customer[customer][1] += 1

    out.append(
        f"{oid} {customer}: {money(subtotal)} - {money(discount)} + {money(vat)}"
        f" = {money(total)}{suffix}"
    )

out.append("")
ranking = sorted(per_customer.items(), key=lambda kv: (-kv[1][0], kv[0]))
for customer, (total_sum, count) in ranking:
    out.append(f"{customer} {money(total_sum)} ({count})")
out.append(f"vat {money(vat_sum)}")

print("\n".join(out))
