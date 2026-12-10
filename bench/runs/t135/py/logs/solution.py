import math
import re
from fractions import Fraction


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def fmt(x, nd):
    neg = x < 0
    scale = 10 ** nd
    n = math.floor(abs(x) * scale + Fraction(1, 2))
    ip, fp = divmod(n, scale)
    body = f"{ip}.{fp:0{nd}d}" if nd else str(ip)
    return "-" + body if neg and n > 0 else body


TIME = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])")
DIGITS = re.compile(r"[0-9]+")
LEVELS = ("ERROR", "INFO", "WARN")


def main():
    good = 0
    bad = 0
    level_count = {lv: 0 for lv in LEVELS}
    services = {}
    error_hours = {}
    for line in read_lines("app.txt"):
        parts = line.split(" ")
        if (
            len(parts) != 4
            or TIME.fullmatch(parts[0]) is None
            or parts[1] not in level_count
            or DIGITS.fullmatch(parts[3]) is None
        ):
            bad += 1
            continue
        good += 1
        ms = int(parts[3])
        level_count[parts[1]] += 1
        s = services.setdefault(parts[2], [0, 0, 0])
        s[0] += ms
        s[1] += 1
        s[2] = max(s[2], ms)
        if parts[1] == "ERROR":
            hour = parts[0][:2]
            error_hours[hour] = error_hours.get(hour, 0) + 1

    print(f"lines={good} bad={bad}")
    for lv in LEVELS:
        print(f"{lv} {level_count[lv]}")
    order = sorted(
        services, key=lambda n: (-Fraction(services[n][0], services[n][1]), n)
    )
    for name in order:
        total, count, biggest = services[name]
        print(f"{name} avg={fmt(Fraction(total, count), 1)} max={biggest}")
    if error_hours:
        top = max(error_hours.values())
        hour = min(h for h in error_hours if error_hours[h] == top)
        print(f"worst_hour={hour} errors={top}")
    else:
        print("worst_hour=none errors=0")


main()
