import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta

PATTERN = re.compile(
    r'^(\S+) - - \[(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) \+0000\] '
    r'"([A-Z]+) (\S+) HTTP/1\.1" (\d{3}) (\d+|-)$'
)
MONTHS = {name: i for i, name in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}

with open("access.log", encoding="utf-8") as f:
    lines = f.read().splitlines()

records = []  # (address, time, path, status, bytes)
malformed = 0
for line in lines:
    match = PATTERN.match(line)
    if match is None:
        malformed += 1
        continue
    address, dd, mon, yyyy, hh, mm, ss, method, raw_path, status, size = match.groups()
    try:
        when = datetime(int(yyyy), MONTHS[mon], int(dd), int(hh), int(mm), int(ss))
    except (KeyError, ValueError):
        malformed += 1
        continue
    path = raw_path.split("?", 1)[0]
    nbytes = 0 if size == "-" else int(size)
    records.append((address, when, path, int(status), nbytes))

print(f"requests {len(records)} malformed {malformed}")

classes = Counter(status // 100 for _, _, _, status, _ in records)
print(f"status 2xx {classes[2]} 3xx {classes[3]} 4xx {classes[4]} 5xx {classes[5]}")

total_bytes = sum(nbytes for _, _, _, _, nbytes in records)
print(f"sent {total_bytes} bytes")

path_count = Counter()
path_bytes = Counter()
for _, _, path, _, nbytes in records:
    path_count[path] += 1
    path_bytes[path] += nbytes
for path in sorted(path_count, key=lambda p: (-path_count[p], p))[:5]:
    count = path_count[path]
    print(f"{path} {count} {path_bytes[path] / count:.1f}")

first_seen = {}
errors = Counter()
for address, _, _, status, _ in records:
    first_seen.setdefault(address, len(first_seen))
    if status >= 400:
        errors[address] += 1
worst = None
worst_count = -1
for address in first_seen:
    if errors[address] > worst_count:
        worst = address
        worst_count = errors[address]
print(f"most errors {worst} {worst_count}")

hours = Counter(when.strftime("%Y-%m-%d %H") for _, when, _, _, _ in records)
busiest = max(sorted(hours), key=lambda h: hours[h])
print(f"busiest hour {busiest}:00 {hours[busiest]}")

times = defaultdict(list)
for address, when, _, _, _ in records:
    times[address].append(when)

sessions = []  # (begin, end, address)
for address in first_seen:
    stamps = sorted(times[address])
    begin = previous = stamps[0]
    for when in stamps[1:]:
        if when - previous > timedelta(minutes=30):
            sessions.append((begin, previous, address))
            begin = when
        previous = when
    sessions.append((begin, previous, address))

longest = min(sessions, key=lambda s: (-(s[1] - s[0]).total_seconds(), s[0], first_seen[s[2]]))
length = int((longest[1] - longest[0]).total_seconds())
print(f"sessions {len(sessions)} longest {length} s by {longest[2]}")
