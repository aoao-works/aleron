import calendar
import re
from datetime import datetime

LINE = re.compile(
    r'^(\S+) - - \[(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) \+0000\] '
    r'"([A-Z]+) (\S+) HTTP/1\.1" (\d{3}) (\d+|-)$'
)
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
GAP = 1800


def main():
    records = []  # (address, epoch seconds, hour key, path, status, bytes)
    malformed = 0
    with open("access.log", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            m = LINE.match(line)
            if not m:
                malformed += 1
                continue
            addr, dd, mon, yyyy, hh, mi, ss, method, target, status, nbytes = m.groups()
            if mon not in MONTHS:
                malformed += 1
                continue
            try:
                when = datetime(int(yyyy), MONTHS[mon], int(dd), int(hh), int(mi), int(ss))
            except ValueError:
                malformed += 1
                continue
            path = target.split("?", 1)[0]
            size = 0 if nbytes == "-" else int(nbytes)
            epoch = calendar.timegm(when.timetuple())
            hour = when.strftime("%Y-%m-%d %H")
            records.append((addr, epoch, hour, path, int(status), size))

    s2 = s3 = s4 = s5 = 0
    sent = 0
    path_count = {}
    path_bytes = {}
    err_count = {}
    hour_count = {}
    per_addr = {}
    for addr, epoch, hour, path, status, size in records:
        c = status // 100
        if c == 2:
            s2 += 1
        elif c == 3:
            s3 += 1
        elif c == 4:
            s4 += 1
        elif c == 5:
            s5 += 1
        sent += size
        path_count[path] = path_count.get(path, 0) + 1
        path_bytes[path] = path_bytes.get(path, 0) + size
        err_count[addr] = err_count.get(addr, 0) + (1 if status >= 400 else 0)
        hour_count[hour] = hour_count.get(hour, 0) + 1
        per_addr.setdefault(addr, []).append(epoch)

    out = []
    out.append(f"requests {len(records)} malformed {malformed}")
    out.append(f"status 2xx {s2} 3xx {s3} 4xx {s4} 5xx {s5}")
    out.append(f"sent {sent} bytes")

    top = sorted(path_count, key=lambda p: (-path_count[p], p))[:5]
    for p in top:
        mean = path_bytes[p] / path_count[p]
        out.append(f"{p} {path_count[p]} {mean:.1f}")

    worst = max(err_count, key=lambda a: err_count[a])
    out.append(f"most errors {worst} {err_count[worst]}")

    busiest = min(hour_count, key=lambda h: (-hour_count[h], h))
    out.append(f"busiest hour {busiest}:00 {hour_count[busiest]}")

    sessions = []  # (negative duration, start, address)
    total_sessions = 0
    for addr, times in per_addr.items():
        start = times[0]
        last = times[0]
        for t in times[1:]:
            if t - last > GAP:
                total_sessions += 1
                sessions.append((-(last - start), start, addr))
                start = t
            last = t
        total_sessions += 1
        sessions.append((-(last - start), start, addr))
    neg_dur, _, who = min(sessions)
    out.append(f"sessions {total_sessions} longest {-neg_dur} s by {who}")

    print("\n".join(out))


main()
