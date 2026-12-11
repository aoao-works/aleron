import re


def parse_time(s):
    if not re.fullmatch(r'\d\d:\d\d', s):
        return None
    h = int(s[:2])
    m = int(s[3:])
    if h > 23 or m > 59:
        return None
    return h * 60 + m


def fmt(x):
    return f"{x // 60:02d}:{x % 60:02d}"


with open('bookings.csv') as f:
    rows = f.read().splitlines()[1:]

rooms = {}
invalid = 0
for line in rows:
    fields = line.split(',')
    if len(fields) != 3:
        invalid += 1
        continue
    room, s, e = [x.strip() for x in fields]
    st = parse_time(s)
    en = parse_time(e)
    if st is None or en is None or en <= st:
        invalid += 1
        continue
    rooms.setdefault(room, []).append((st, en))

out = []
for room in sorted(rooms):
    ivs = sorted(rooms[room])
    merged = []
    for st, en in ivs:
        if merged and st <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], en)
        else:
            merged.append([st, en])
    busy = sum(e - s for s, e in merged)
    best_gap = 0
    best = None
    prev = 540
    for s, e in merged:
        if s - prev > best_gap:
            best_gap = s - prev
            best = (prev, s)
        prev = max(prev, e)
    if 1080 - prev > best_gap:
        best_gap = 1080 - prev
        best = (prev, 1080)
    gap = f"{fmt(best[0])}-{fmt(best[1])}" if best_gap > 0 else "none"
    spans = " ".join(f"{fmt(s)}-{fmt(e)}" for s, e in merged)
    out.append(f"{room}: {spans} busy={busy} gap={gap}")

out.append(f"invalid={invalid}")
print("\n".join(out))
