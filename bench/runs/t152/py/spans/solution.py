import re

TIME = re.compile(r'([0-9]{2}):([0-9]{2})')
OPEN_FROM = 9 * 60
OPEN_TO = 18 * 60


def to_minutes(text):
    m = TIME.fullmatch(text)
    if m is None:
        return None
    hours, minutes = int(m.group(1)), int(m.group(2))
    if hours > 23 or minutes > 59:
        return None
    return hours * 60 + minutes


def clock(minutes):
    return f'{minutes // 60:02d}:{minutes % 60:02d}'


def main():
    with open('bookings.csv', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()

    rooms = {}
    invalid = 0
    for line in lines[1:]:
        fields = line.split(',')
        if len(fields) != 3:
            invalid += 1
            continue
        room, start_text, end_text = fields
        start = to_minutes(start_text)
        end = to_minutes(end_text)
        if start is None or end is None or end <= start:
            invalid += 1
            continue
        rooms.setdefault(room, []).append((start, end))

    for room in sorted(rooms):
        bookings = sorted(rooms[room])
        merged = []
        for start, end in bookings:
            if merged and start <= merged[-1][1]:
                if end > merged[-1][1]:
                    merged[-1][1] = end
            else:
                merged.append([start, end])

        busy = sum(end - start for start, end in merged)

        best_gap = None
        cursor = OPEN_FROM
        for start, end in merged:
            gap_start = max(cursor, OPEN_FROM)
            gap_end = min(start, OPEN_TO)
            if gap_end - gap_start > 0:
                if best_gap is None or gap_end - gap_start > best_gap[1] - best_gap[0]:
                    best_gap = (gap_start, gap_end)
            cursor = max(cursor, end)
        gap_start = max(cursor, OPEN_FROM)
        if OPEN_TO - gap_start > 0:
            if best_gap is None or OPEN_TO - gap_start > best_gap[1] - best_gap[0]:
                best_gap = (gap_start, OPEN_TO)

        spans = ' '.join(f'{clock(s)}-{clock(e)}' for s, e in merged)
        gap = 'none' if best_gap is None else f'{clock(best_gap[0])}-{clock(best_gap[1])}'
        print(f'{room}: {spans} busy={busy} gap={gap}')

    print(f'invalid={invalid}')


main()
