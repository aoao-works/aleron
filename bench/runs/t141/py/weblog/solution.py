import calendar
import datetime
import re
from collections import Counter

PAT = re.compile(
    r'(\S+) - - \[(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) \+0000\] '
    r'"([A-Z]+) (\S+) HTTP/1\.1" (\d{3}) (\d+|-)'
)
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def main():
    reqs = []  # (addr, epoch, hour_key, path, status, bytes)
    malformed = 0
    with open("access.log", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            m = PAT.fullmatch(line)
            if not m:
                malformed += 1
                continue
            addr, dd, mon, yyyy, hh, mi, ss, method, target, status, nbytes = m.groups()
            if mon not in MONTHS:
                malformed += 1
                continue
            try:
                dt = datetime.datetime(int(yyyy), MONTHS[mon], int(dd), int(hh), int(mi), int(ss))
            except ValueError:
                malformed += 1
                continue
            epoch = calendar.timegm(dt.timetuple())
            hour_key = dt.strftime("%Y-%m-%d %H")
            path = target.split("?", 1)[0]
            size = 0 if nbytes == "-" else int(nbytes)
            reqs.append((addr, epoch, hour_key, path, int(status), size))

    n = len(reqs)
    print(f"requests {n} malformed {malformed}")

    classes = Counter(r[4] // 100 for r in reqs)
    print(f"status 2xx {classes[2]} 3xx {classes[3]} 4xx {classes[4]} 5xx {classes[5]}")

    sent = sum(r[5] for r in reqs)
    print(f"sent {sent} bytes")

    path_count = Counter()
    path_bytes = Counter()
    for r in reqs:
        path_count[r[3]] += 1
        path_bytes[r[3]] += r[5]
    top = sorted(path_count, key=lambda p: (-path_count[p], p))[:5]
    for p in top:
        mean = path_bytes[p] / path_count[p]
        print(f"{p} {path_count[p]} {mean:.1f}")

    # addresses in order of first appearance
    errors = {}
    for r in reqs:
        errors.setdefault(r[0], 0)
        if r[4] >= 400:
            errors[r[0]] += 1
    best_addr = None
    best_err = -1
    for a, e in errors.items():
        if e > best_err:
            best_addr, best_err = a, e
    print(f"most errors {best_addr} {best_err}")

    hours = Counter(r[2] for r in reqs)
    hour = min(hours, key=lambda h: (-hours[h], h))
    print(f"busiest hour {hour}:00 {hours[hour]}")

    by_addr = {}
    for r in reqs:
        by_addr.setdefault(r[0], []).append(r[1])
    sessions = 0
    longest = -1
    longest_start = None
    longest_addr = None
    for addr, times in by_addr.items():
        times.sort()
        start = prev = times[0]
        spans = []
        for t in times[1:]:
            if t - prev > 30 * 60:
                spans.append((start, prev))
                start = t
            prev = t
        spans.append((start, prev))
        for s, e in spans:
            sessions += 1
            length = e - s
            if length > longest or (length == longest and s < longest_start):
                longest, longest_start, longest_addr = length, s, addr
    print(f"sessions {sessions} longest {longest} s by {longest_addr}")


main()
