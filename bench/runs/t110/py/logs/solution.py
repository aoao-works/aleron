from fractions import Fraction

LEVELS = ("ERROR", "INFO", "WARN")
DIGITS = frozenset("0123456789")


def is_digits(text, width=None):
    if not text or any(c not in DIGITS for c in text):
        return False
    return width is None or len(text) == width


def format_avg(total, count):
    # Round half up to one decimal place, using exact integer arithmetic.
    tenths = (20 * total + count) // (2 * count)
    return f"{tenths // 10}.{tenths % 10}"


def main():
    with open("app.txt", "r", encoding="utf-8", newline="") as fh:
        text = fh.read()

    raw_lines = text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()

    good = []
    bad = 0
    for line in raw_lines:
        if line.endswith("\r"):
            line = line[:-1]
        parts = line.split(" ")
        if len(parts) != 4:
            bad += 1
            continue
        clock, level, service, ms = parts
        if len(clock) != 5 or clock[2] != ":":
            bad += 1
            continue
        hh, mm = clock[:2], clock[3:]
        if not (is_digits(hh, 2) and is_digits(mm, 2)):
            bad += 1
            continue
        if int(hh) > 23 or int(mm) > 59:
            bad += 1
            continue
        if level not in LEVELS or not service or not is_digits(ms):
            bad += 1
            continue
        good.append((int(hh), level, service, int(ms)))

    level_counts = {lv: 0 for lv in LEVELS}
    services = {}  # name -> [sum_ms, count, max_ms]
    errors_by_hour = [0] * 24
    for hour, level, service, ms in good:
        level_counts[level] += 1
        stats = services.setdefault(service, [0, 0, 0])
        stats[0] += ms
        stats[1] += 1
        if ms > stats[2]:
            stats[2] = ms
        if level == "ERROR":
            errors_by_hour[hour] += 1

    out = [f"lines={len(good)} bad={bad}"]
    for lv in LEVELS:
        out.append(f"{lv} {level_counts[lv]}")

    order = sorted(
        services,
        key=lambda name: (-Fraction(services[name][0], services[name][1]), name),
    )
    for name in order:
        total, count, largest = services[name]
        out.append(f"{name} avg={format_avg(total, count)} max={largest}")

    # max() returns the first maximal element, so ties go to the earliest hour.
    worst = max(range(24), key=lambda h: errors_by_hour[h])
    out.append(f"worst_hour={worst:02d} errors={errors_by_hour[worst]}")

    print("\n".join(out))


if __name__ == "__main__":
    main()
