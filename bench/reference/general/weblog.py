import re
from datetime import datetime

FORM = re.compile(r'(\S+) - - \[(\d\d/\w{3}/\d{4}:\d\d:\d\d:\d\d) \+0000\] "[A-Z]+ (\S+) HTTP/1\.1" (\d{3}) (\d+|-)')
n = bad = sent = 0
status, paths, errors, hours, open_, sessions = {}, {}, {}, {}, {}, []
for line in open("access.log", encoding="utf-8"):
    m = FORM.fullmatch(line.rstrip("\n"))
    if not m:
        bad += 1
        continue
    n += 1
    ip, when, path, code, size = m.groups()
    t = datetime.strptime(when, "%d/%b/%Y:%H:%M:%S")
    size = 0 if size == "-" else int(size)
    sent += size
    status[code[0]] = status.get(code[0], 0) + 1
    path = path.split("?")[0]
    p = paths.setdefault(path, [0, 0])
    p[0] += 1
    p[1] += size
    if code[0] in "45":
        errors[ip] = errors.get(ip, 0) + 1
    h = t.strftime("%Y-%m-%d %H")
    hours[h] = hours.get(h, 0) + 1
    s = open_.get(ip)
    if s is None or (t - s[1]).total_seconds() > 1800:
        s = open_[ip] = [t, t, ip]
        sessions.append(s)
    s[1] = t
print(f"requests {n} malformed {bad}")
print("status " + " ".join(f"{k}xx {status.get(k, 0)}" for k in "2345"))
print(f"sent {sent} bytes")
for p in sorted(paths, key=lambda p: (-paths[p][0], p))[:5]:
    print(f"{p} {paths[p][0]} {paths[p][1] / paths[p][0]:.1f}")
w = max(errors, key=errors.get)
print(f"most errors {w} {errors[w]}")
b = min(hours, key=lambda h: (-hours[h], h))
print(f"busiest hour {b}:00 {hours[b]}")
s = max(sessions, key=lambda s: s[1] - s[0])
print(f"sessions {len(sessions)} longest {int((s[1] - s[0]).total_seconds())} s by {s[2]}")
