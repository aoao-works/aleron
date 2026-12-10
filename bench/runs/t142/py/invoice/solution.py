import json
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def cents(x):
    return Decimal(x).quantize(CENT, rounding=ROUND_HALF_UP)


def money(x):
    return f"{cents(x):.2f}"


def main():
    with open("rates.json", encoding="utf-8") as f:
        rates = json.load(f)
    with open("orders.json", encoding="utf-8") as f:
        orders = json.load(f)
    vat_rates = rates.get("vat", {})
    coupons = rates.get("coupons", {})

    out = []
    summary = {}  # customer -> [sum of totals, count]
    vat_total = Decimal("0")

    for o in orders:
        oid = o["id"]
        lines = o.get("lines") or []
        if not lines:
            out.append(f"{oid} rejected: no lines")
            continue
        if any(line["qty"] < 1 for line in lines):
            out.append(f"{oid} rejected: quantity")
            continue

        subtotal = Decimal("0")
        for line in lines:
            subtotal += Decimal(str(line["qty"])) * Decimal(str(line["price"]))

        discount = Decimal("0")
        suffix = ""
        coupon = o.get("coupon")
        if coupon is not None:
            c = coupons.get(coupon)
            if c is None:
                suffix = f" (unknown coupon {coupon})"
            elif "percent" in c:
                discount = cents(subtotal * Decimal(str(c["percent"])) / Decimal("100"))
            else:
                if subtotal >= Decimal(str(c["min"])):
                    discount = cents(Decimal(str(c["amount"])))

        base = subtotal - discount
        rate = vat_rates.get(o.get("country"), 0)
        vat = cents(base * Decimal(str(rate)) / Decimal("100"))
        total = base + vat

        customer = o["customer"]
        out.append(
            f"{oid} {customer}: {money(subtotal)} - {money(discount)} + {money(vat)} = {money(total)}{suffix}"
        )

        entry = summary.setdefault(customer, [Decimal("0"), 0])
        entry[0] += total
        entry[1] += 1
        vat_total += vat

    out.append("")
    ordered = sorted(summary.items(), key=lambda kv: (-kv[1][0], kv[0]))
    for name, (s, n) in ordered:
        out.append(f"{name} {money(s)} ({n})")
    out.append(f"vat {money(vat_total)}")

    print("\n".join(out))


main()
