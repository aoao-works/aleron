import re


TIME = re.compile(r"([0-9]{2}):([0-9]{2})")
OPEN_START = 9 * 60
OPEN_END = 18 * 60


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def to_min(text):
    m = TIME.fullmatch(text)
    if m is None:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        return None
    return h * 60 + mi


def hm(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main():
    lines = read_lines("bookings.csv")
    bookings = {}
    invalid = 0
    for raw in lines[1:]:
        parts = raw.split(",")
        if len(parts) != 3:
            invalid += 1
            continue
        room, a, b = parts
        s = to_min(a)
        e = to_min(b)
        if s is None or e is None or e <= s:
            invalid += 1
            continue
        bookings.setdefault(room, []).append((s, e))

    for room in sorted(bookings):
        merged = []
        for s, e in sorted(bookings[room]):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        busy = sum(e - s for s, e in merged)

        gap_best = None
        cur = OPEN_START
        for s, e in merged:
            if s > cur:
                gs, ge = cur, min(s, OPEN_END)
                if ge > gs and (gap_best is None or ge - gs > gap_best[0]):
                    gap_best = (ge - gs, gs, ge)
            cur = max(cur, e)
        if OPEN_END > cur:
            gs, ge = cur, OPEN_END
            if gap_best is None or ge - gs > gap_best[0]:
                gap_best = (ge - gs, gs, ge)
        gap = "none" if gap_best is None else f"{hm(gap_best[1])}-{hm(gap_best[2])}"

        spans = " ".join(f"{hm(s)}-{hm(e)}" for s, e in merged)
        print(f"{room}: {spans} busy={busy} gap={gap}")

    print(f"invalid={invalid}")


main()
