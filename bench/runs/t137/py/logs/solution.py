import re
from fractions import Fraction

TIME_RE = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])")
MS_RE = re.compile(r"[0-9]+")
LEVELS = ["ERROR", "INFO", "WARN"]


def fmt1(q):
    # Fraction -> string with 1 decimal, half up
    x = (q * 10 + Fraction(1, 2))
    n = x.numerator // x.denominator
    return "%d.%d" % (n // 10, n % 10)


def main():
    with open("app.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    good = 0
    bad = 0
    level_count = {lv: 0 for lv in LEVELS}
    svc_total = {}
    svc_count = {}
    svc_max = {}
    err_hour = {"%02d" % h: 0 for h in range(24)}

    for line in lines:
        parts = line.split(" ")
        ok = False
        if len(parts) == 4:
            hh_mm, level, service, ms = parts
            if TIME_RE.fullmatch(hh_mm) and level in level_count and MS_RE.fullmatch(ms):
                ok = True
        if not ok:
            bad += 1
            continue
        good += 1
        hh_mm, level, service, ms = parts
        ms = int(ms)
        level_count[level] += 1
        svc_total[service] = svc_total.get(service, 0) + ms
        svc_count[service] = svc_count.get(service, 0) + 1
        svc_max[service] = max(svc_max.get(service, 0), ms)
        if level == "ERROR":
            err_hour[hh_mm[:2]] += 1

    print("lines=%d bad=%d" % (good, bad))
    for lv in LEVELS:
        print("%s %d" % (lv, level_count[lv]))

    services = sorted(svc_total, key=lambda s: (-Fraction(svc_total[s], svc_count[s]), s))
    for s in services:
        avg = Fraction(svc_total[s], svc_count[s])
        print("%s avg=%s max=%d" % (s, fmt1(avg), svc_max[s]))

    worst = None
    for h in sorted(err_hour):
        if worst is None or err_hour[h] > err_hour[worst]:
            worst = h
    print("worst_hour=%s errors=%d" % (worst, err_hour[worst]))


main()
