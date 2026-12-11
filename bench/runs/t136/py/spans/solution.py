import re

TIME = re.compile(r"\d\d:\d\d")


def tm(s):
    if not TIME.fullmatch(s):
        return None
    h = int(s[:2])
    m = int(s[3:])
    if h > 23 or m > 59:
        return None
    return h * 60 + m


def hm(t):
    return f"{t // 60:02d}:{t % 60:02d}"


rooms = {}
invalid = 0
with open("bookings.csv") as f:
    lines = f.read().splitlines()

for line in lines[1:]:
    if not line.strip():
        continue
    p = [x.strip() for x in line.split(",")]
    if len(p) != 3:
        invalid += 1
        continue
    s = tm(p[1])
    e = tm(p[2])
    if s is None or e is None or e <= s:
        invalid += 1
        continue
    rooms.setdefault(p[0], []).append((s, e))

out = []
for room in sorted(rooms):
    merged = []
    for s, e in sorted(rooms[room]):
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    busy = sum(e - s for s, e in merged)
    spans = " ".join(f"{hm(s)}-{hm(e)}" for s, e in merged)
    gaps = []
    prev = 540
    for s, e in merged:
        if s > prev:
            gaps.append((prev, s))
        prev = max(prev, e)
    if prev < 1080:
        gaps.append((prev, 1080))
    best = None
    for g in gaps:
        if best is None or g[1] - g[0] > best[1] - best[0]:
            best = g
    gap = "none" if best is None else f"{hm(best[0])}-{hm(best[1])}"
    out.append(f"{room}: {spans} busy={busy} gap={gap}")

out.append(f"invalid={invalid}")
print("\n".join(out))
