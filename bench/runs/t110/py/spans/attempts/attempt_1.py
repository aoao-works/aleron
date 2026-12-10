import re

TIME_RE = re.compile(r'^(\d{2}):(\d{2})$')
DAY_START = 9 * 60
DAY_END = 18 * 60


def parse_time(text):
    m = TIME_RE.match(text)
    if not m:
        return None
    hours, minutes = int(m.group(1)), int(m.group(2))
    if hours > 23 or minutes > 59:
        return None
    return hours * 60 + minutes


def fmt(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main():
    with open('bookings.csv', encoding='utf-8') as f:
        lines = f.read().splitlines()

    rooms = {}
    invalid = 0
    for idx, line in enumerate(lines):
        if idx == 0 and line.strip() == 'room,start,end':
            continue
        if line.strip() == '':
            continue
        parts = line.split(',')
        if len(parts) != 3:
            invalid += 1
            continue
        room, start_text, end_text = parts
        start = parse_time(start_text)
        end = parse_time(end_text)
        if start is None or end is None or end <= start:
            invalid += 1
            continue
        rooms.setdefault(room, []).append((start, end))

    out = []
    for room in sorted(rooms):
        merged = []
        for start, end in sorted(rooms[room]):
            if merged and start <= merged[-1][1]:
                if end > merged[-1][1]:
                    merged[-1][1] = end
            else:
                merged.append([start, end])

        busy = sum(end - start for start, end in merged)

        best_len = 0
        best = None
        cursor = DAY_START
        for start, end in merged:
            if start - cursor > best_len:
                best_len = start - cursor
                best = (cursor, start)
            cursor = max(cursor, end)
        if DAY_END - cursor > best_len:
            best_len = DAY_END - cursor
            best = (cursor, DAY_END)

        gap = f"{fmt(best[0])}-{fmt(best[1])}" if best else 'none'
        spans = ' '.join(f"{fmt(s)}-{fmt(e)}" for s, e in merged)
        out.append(f"{room}: {spans} busy={busy} gap={gap}")

    out.append(f"invalid={invalid}")
    print('\n'.join(out))


if __name__ == '__main__':
    main()
