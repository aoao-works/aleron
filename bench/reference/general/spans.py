import re


def mins(s):
    if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", s):
        raise ValueError
    return int(s[:2]) * 60 + int(s[3:])


fmt = lambda a, b: f"{a // 60:02}:{a % 60:02}-{b // 60:02}:{b % 60:02}"
rooms, invalid = {}, 0
for line in open("bookings.csv", encoding="utf-8").read().splitlines()[1:]:
    try:
        room, a, b = line.split(",")
        a, b = mins(a), mins(b)
        if b <= a:
            raise ValueError
        rooms.setdefault(room, []).append((a, b))
    except ValueError:
        invalid += 1
for room in sorted(rooms):
    out = []
    for a, b in sorted(rooms[room]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    edges = [9 * 60] + [t for s in out for t in s] + [18 * 60]
    gaps = [(edges[i + 1] - edges[i], -edges[i]) for i in range(0, len(edges), 2)]
    n, a = max(gaps)
    print(f"{room}: {' '.join(fmt(*s) for s in out)} busy={sum(b - a for a, b in out)} gap={fmt(-a, -a + n) if n else 'none'}")
print(f"invalid={invalid}")
