import re
from collections import defaultdict
from fractions import Fraction

TIME_RE = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])")
MS_RE = re.compile(r"[0-9]+")
LEVELS = ("ERROR", "INFO", "WARN")


def main():
    with open("app.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    good = 0
    bad = 0
    level_counts = defaultdict(int)
    service_sum = defaultdict(int)
    service_count = defaultdict(int)
    service_max = {}
    error_hours = defaultdict(int)

    for line in lines:
        parts = line.split(" ")
        if (
            len(parts) != 4
            or not TIME_RE.fullmatch(parts[0])
            or parts[1] not in LEVELS
            or not MS_RE.fullmatch(parts[3])
        ):
            bad += 1
            continue
        good += 1
        hour, _minute = parts[0].split(":")
        level, service, ms = parts[1], parts[2], int(parts[3])
        level_counts[level] += 1
        service_sum[service] += ms
        service_count[service] += 1
        if service not in service_max or ms > service_max[service]:
            service_max[service] = ms
        if level == "ERROR":
            error_hours[hour] += 1

    print(f"lines={good} bad={bad}")
    for level in sorted(LEVELS):
        print(f"{level} {level_counts[level]}")

    services = sorted(
        service_sum,
        key=lambda s: (-Fraction(service_sum[s], service_count[s]), s),
    )
    for service in services:
        avg = service_sum[service] / service_count[service]
        print(f"{service} avg={avg:.1f} max={service_max[service]}")

    worst_hour = None
    worst_count = 0
    for hour in sorted(error_hours):
        if error_hours[hour] > worst_count:
            worst_count = error_hours[hour]
            worst_hour = hour
    if worst_hour is None:
        print("worst_hour=none errors=0")
    else:
        print(f"worst_hour={worst_hour} errors={worst_count}")


main()
