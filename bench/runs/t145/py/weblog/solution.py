import re
from collections import Counter, defaultdict
from datetime import datetime

LINE = re.compile(
    r'(\S+) - - \[(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) \+0000\] '
    r'"([A-Z]+) (\S+) HTTP/1\.1" (\d{3}) (\d+|-)'
)
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}

with open("access.log", encoding="utf-8") as f:
    lines = f.read().splitlines()

records = []  # (time, address, path, status, bytes)
malformed = 0
for line in lines:
    m = LINE.fullmatch(line)
    if m is None or m.group(3) not in MONTHS:
        malformed += 1
        continue
    addr, dd, mon, yyyy, hh, mi, ss, method, path, status, size = m.groups()
    try:
        when = datetime(int(yyyy), MONTHS[mon], int(dd), int(hh), int(mi), int(ss))
    except ValueError:
        malformed += 1
        continue
    path = path.split("?", 1)[0]
    nbytes = 0 if size == "-" else int(size)
    records.append((when, addr, path, int(status), nbytes))

classes = Counter(r[3] // 100 for r in records)
sent = sum(r[4] for r in records)

path_count = Counter()
path_bytes = Counter()
for when, addr, path, status, nbytes in records:
    path_count[path] += 1
    path_bytes[path] += nbytes

errors = Counter()
first_seen = {}
for i, (when, addr, path, status, nbytes) in enumerate(records):
    first_seen.setdefault(addr, i)
    if status >= 400:
        errors[addr] += 1
worst = min(first_seen, key=lambda a: (-errors[a], first_seen[a]))

hour_count = Counter(f"{r[0]:%Y-%m-%d %H}" for r in records)
hour, hour_requests = min(hour_count.items(), key=lambda kv: (-kv[1], kv[0]))

by_addr = defaultdict(list)
for when, addr, *_ in records:
    by_addr[addr].append(when)

sessions = []  # (start, end, address)
for addr, times in by_addr.items():
    times.sort()
    start = prev = times[0]
    for t in times[1:]:
        if (t - prev).total_seconds() > 30 * 60:
            sessions.append((start, prev, addr))
            start = t
        prev = t
    sessions.append((start, prev, addr))

s_start, s_end, s_addr = min(
    sessions, key=lambda s: (-(s[1] - s[0]).total_seconds(), s[0]))
longest = int((s_end - s_start).total_seconds())

print(f"requests {len(records)} malformed {malformed}")
print(f"status 2xx {classes[2]} 3xx {classes[3]} 4xx {classes[4]} 5xx {classes[5]}")
print(f"sent {sent} bytes")
top = sorted(path_count, key=lambda p: (-path_count[p], p))[:5]
for p in top:
    mean = path_bytes[p] / path_count[p]
    print(f"{p} {path_count[p]} {mean:.1f}")
print(f"most errors {worst} {errors[worst]}")
print(f"busiest hour {hour}:00 {hour_requests}")
print(f"sessions {len(sessions)} longest {longest} s by {s_addr}")
