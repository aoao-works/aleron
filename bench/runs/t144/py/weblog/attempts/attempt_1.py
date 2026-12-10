import re
from collections import defaultdict
from datetime import datetime

LINE = re.compile(
    r'(\S+) - - \[(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) \+0000\] '
    r'"(\S+) (\S+) HTTP/1\.1" (\d{3}) (\d+|-)'
)
MONTHS = {name: i for i, name in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}


def parse(line):
    m = LINE.fullmatch(line)
    if m is None:
        return None
    addr, dd, mon, yyyy, hh, mm, ss, method, target, status, nbytes = m.groups()
    if mon not in MONTHS:
        return None
    try:
        when = datetime(int(yyyy), MONTHS[mon], int(dd), int(hh), int(mm), int(ss))
    except ValueError:
        return None
    path = target.split("?", 1)[0]
    size = 0 if nbytes == "-" else int(nbytes)
    return addr, when, path, int(status), size


records = []
malformed = 0
with open("access.log", encoding="utf-8") as f:
    for line in f:
        rec = parse(line.rstrip("\r\n"))
        if rec is None:
            malformed += 1
        else:
            records.append(rec)

classes = {"2": 0, "3": 0, "4": 0, "5": 0}
total_bytes = 0
path_count = defaultdict(int)
path_bytes = defaultdict(int)
err_count = defaultdict(int)
first_seen = {}
hour_count = defaultdict(int)
by_addr = defaultdict(list)

for idx, (addr, when, path, status, size) in enumerate(records):
    if addr not in first_seen:
        first_seen[addr] = idx
    k = str(status)[0]
    if k in classes:
        classes[k] += 1
    total_bytes += size
    path_count[path] += 1
    path_bytes[path] += size
    if status >= 400:
        err_count[addr] += 1
    hour_count[when.strftime("%Y-%m-%d %H")] += 1
    by_addr[addr].append(when)

out = []
out.append(f"requests {len(records)} malformed {malformed}")
out.append(
    f"status 2xx {classes['2']} 3xx {classes['3']} 4xx {classes['4']} 5xx {classes['5']}"
)
out.append(f"sent {total_bytes} bytes")

top_paths = sorted(path_count, key=lambda p: (-path_count[p], p))[:5]
for p in top_paths:
    mean = path_bytes[p] / path_count[p]
    out.append(f"{p} {path_count[p]} {mean:.1f}")

if err_count:
    worst = min(err_count, key=lambda a: (-err_count[a], first_seen[a]))
    out.append(f"most errors {worst} {err_count[worst]}")

busiest = min(hour_count, key=lambda h: (-hour_count[h], h))
out.append(f"busiest hour {busiest}:00 {hour_count[busiest]}")

sessions = []
for addr, times in by_addr.items():
    times.sort()
    start = times[0]
    prev = times[0]
    for t in times[1:]:
        if (t - prev).total_seconds() > 1800:
            sessions.append((start, (prev - start).total_seconds(), addr))
            start = t
        prev = t
    sessions.append((start, (prev - start).total_seconds(), addr))

first_start, length, who = min(sessions, key=lambda s: (-s[1], s[0]))
out.append(f"sessions {len(sessions)} longest {int(length)} s by {who}")

print("\n".join(out))
