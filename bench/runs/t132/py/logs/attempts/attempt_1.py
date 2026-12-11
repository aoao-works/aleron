import math
import re
from fractions import Fraction

LEVELS = ("ERROR", "INFO", "WARN")


def fmt_fixed(value, digits):
    """Format an exact Fraction with `digits` decimals, rounding half up."""
    neg = value < 0
    scaled = abs(value) * 10 ** digits
    n = math.floor(scaled + Fraction(1, 2))
    s = str(n).rjust(digits + 1, "0")
    text = s[:-digits] + "." + s[-digits:]
    if neg and n != 0:
        text = "-" + text
    return text


def main():
    with open("app.txt", encoding="utf-8") as f:
        data = f.read()
    lines = data.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    good = []
    bad = 0
    for line in lines:
        parts = line.split(" ")
        if len(parts) != 4:
            bad += 1
            continue
        hh, mm, level, ms = parts
        ok = (
            re.fullmatch(r"[0-9]{2}", hh) is not None
            and int(hh) <= 23
            and re.fullmatch(r"[0-9]{2}", mm) is not None
            and int(mm) <= 59
            and level in LEVELS
            and re.fullmatch(r"[0-9]+", ms) is not None
        )
        if not ok:
            bad += 1
            continue
        good.append((hh, level, parts[2], int(ms)))

    print(f"lines={len(good)} bad={bad}")

    level_counts = {lv: 0 for lv in LEVELS}
    services = {}
    error_hours = {}
    for hh, level, service, ms in good:
        level_counts[level] += 1
        if service not in services:
            services[service] = [0, 0, 0]
        acc = services[service]
        acc[0] += ms
        acc[1] += 1
        acc[2] = max(acc[2], ms)
        if level == "ERROR":
            error_hours[hh] = error_hours.get(hh, 0) + 1

    for lv in sorted(LEVELS):
        print(f"{lv} {level_counts[lv]}")

    ranked = sorted(
        services.items(),
        key=lambda kv: (-Fraction(kv[1][0], kv[1][1]), kv[0]),
    )
    for name, (total, count, mx) in ranked:
        avg = fmt_fixed(Fraction(total, count), 1)
        print(f"{name} avg={avg} max={mx}")

    if error_hours:
        hh, n = sorted(error_hours.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    else:
        hh, n = "00", 0
    print(f"worst_hour={hh} errors={n}")


main()
