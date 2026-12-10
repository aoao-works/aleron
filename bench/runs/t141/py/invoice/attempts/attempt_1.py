import json
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def cents(x):
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def fmt(x):
    return format(cents(x), "f")


def dec(v):
    return Decimal(str(v))


def main():
    with open("orders.json", encoding="utf-8") as f:
        orders = json.load(f)
    with open("rates.json", encoding="utf-8") as f:
        rates = json.load(f)
    vat_rates = rates.get("vat", {})
    coupons = rates.get("coupons", {})

    out = []
    totals = {}  # customer -> [sum of totals, number of orders]
    vat_sum = Decimal(0)

    for order in orders:
        oid = str(order["id"])
        lines = order.get("lines") or []
        if not lines:
            out.append(f"{oid} rejected: no lines")
            continue
        if any(dec(line["qty"]) < 1 for line in lines):
            out.append(f"{oid} rejected: quantity")
            continue

        subtotal = Decimal(0)
        for line in lines:
            subtotal += dec(line["qty"]) * dec(line["price"])

        discount = Decimal(0)
        unknown = ""
        coupon = order.get("coupon")
        if coupon is not None:
            rule = coupons.get(coupon)
            if rule is None:
                unknown = f" (unknown coupon {coupon})"
            elif "percent" in rule:
                discount = cents(subtotal * dec(rule["percent"]) / 100)
            elif "amount" in rule:
                if subtotal >= dec(rule["min"]):
                    discount = dec(rule["amount"])

        vat_pct = vat_rates.get(order.get("country"), 0)
        vat = cents((subtotal - discount) * dec(vat_pct) / 100)
        total = subtotal - discount + vat

        customer = order["customer"]
        out.append(
            f"{oid} {customer}: {fmt(subtotal)} - {fmt(discount)} + {fmt(vat)} = {fmt(total)}{unknown}"
        )

        entry = totals.setdefault(customer, [Decimal(0), 0])
        entry[0] += total
        entry[1] += 1
        vat_sum += vat

    out.append("")
    ranked = sorted(totals.items(), key=lambda kv: (-kv[1][0], kv[0]))
    for customer, (s, n) in ranked:
        out.append(f"{customer} {fmt(s)} ({n})")
    out.append(f"vat {fmt(vat_sum)}")

    print("\n".join(out))


main()
