import re
from collections import defaultdict
from datetime import datetime, timedelta

LINE = re.compile(
    r'^(\S+) - - \[(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) \+0000\] '
    r'"([A-Z]+) (\S+) HTTP/1\.1" (\d{3}) (\d+|-)$'
)

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}

requests = []  # (time, address, path, status, bytes)
malformed = 0

with open("access.log", encoding="utf-8") as f:
    for raw in f.read().splitlines():
        m = LINE.match(raw)
        if not m:
            malformed += 1
            continue
        address, day, mon, year, hh, mm, ss, method, path, status, size = m.groups()
        if mon not in MONTHS:
            malformed += 1
            continue
        try:
            when = datetime(int(year), MONTHS[mon], int(day), int(hh), int(mm), int(ss))
        except ValueError:
            malformed += 1
            continue
        path = path.split("?", 1)[0]
        nbytes = 0 if size == "-" else int(size)
        requests.append((when, address, path, int(status), nbytes))

print(f"requests {len(requests)} malformed {malformed}")

classes = defaultdict(int)
for _, _, _, status, _ in requests:
    classes[status // 100] += 1
print(f"status 2xx {classes[2]} 3xx {classes[3]} 4xx {classes[4]} 5xx {classes[5]}")

sent = sum(r[4] for r in requests)
print(f"sent {sent} bytes")

# paths
path_count = defaultdict(int)
path_bytes = defaultdict(int)
for _, _, path, _, nbytes in requests:
    path_count[path] += 1
    path_bytes[path] += nbytes
top_paths = sorted(path_count, key=lambda p: (-path_count[p], p))[:5]
for p in top_paths:
    mean = path_bytes[p] / path_count[p]
    print(f"{p} {path_count[p]} {mean:.1f}")

# most errors: dict keeps first-seen order, max returns the first maximum
errors = {}
for _, address, _, status, _ in requests:
    errors.setdefault(address, 0)
    if status >= 400:
        errors[address] += 1
worst = max(errors, key=lambda a: errors[a])
print(f"most errors {worst} {errors[worst]}")

# busiest hour
hours = defaultdict(int)
for when, _, _, _, _ in requests:
    hours[when.strftime("%Y-%m-%d %H")] += 1
busiest = min(hours, key=lambda h: (-hours[h], h))
print(f"busiest hour {busiest}:00 {hours[busiest]}")

# sessions per address
by_address = defaultdict(list)
for when, address, _, _, _ in requests:
    by_address[address].append(when)

gap = timedelta(minutes=30)
sessions = []  # (start, length_seconds, address)
for address, times in by_address.items():
    times.sort()
    start = times[0]
    last = times[0]
    for t in times[1:]:
        if t - last > gap:
            sessions.append((start, (last - start).total_seconds(), address))
            start = t
        last = t
    sessions.append((start, (last - start).total_seconds(), address))

best = min(sessions, key=lambda s: (-s[1], s[0]))
print(f"sessions {len(sessions)} longest {int(best[1])} s by {best[2]}")
