# Task: invoice — totals of orders

Files (in the working directory; copies are in `bench/data/invoice/`):
- `orders.json`: a list of orders, e.g. `{"id": "A1", "customer": "Ann", "country": "FR", "coupon": "SAVE10", "lines": [{"sku": "pen",
  "qty": 2, "price": "12.50"}]}`. `coupon` is missing or null when there is none. Prices are texts with two decimals.
- `rates.json`: `{"vat": {"FR": 20, ...}, "coupons": {"SAVE10": {"percent": 10}, "FIVER": {"amount": "5.00", "min": "40.00"}}}`.

For each order, in the order of the file, print one line. Amounts have two decimals; every rounding to cents is half up (2.345 -> 2.35).

- `<id> rejected: no lines` when it has no lines, or `<id> rejected: quantity` when some line's qty is below 1
- otherwise `<id> <customer>: <subtotal> - <discount> + <vat> = <total>`
  - subtotal: the sum of qty × price
  - discount: `percent` of the subtotal, rounded to cents; or `amount`, if the subtotal is at least `min` (else 0). A coupon that
    is not in `rates.json` gives 0, and ` (unknown coupon <name>)` is added at the end of the line.
  - vat: the country's percentage of (subtotal − discount), rounded to cents; a country that is not listed pays 0

Then an empty line, then one line per customer with at least one order that was not rejected, `<customer> <sum of the totals> (<number of
those orders>)`, the largest sum first (equal sums: in alphabetical order). Then `vat <sum of all vat>`.

Pass: the output is exactly right.
