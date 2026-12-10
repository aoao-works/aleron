import re

TIME = re.compile(r'([0-9]{2}):([0-9]{2})')


def parse_time(text):
    match = TIME.fullmatch(text)
    if match is None:
        return None
    hours, minutes = int(match.group(1)), int(match.group(2))
    if hours > 23 or minutes > 59:
        return None
    return hours * 60 + minutes


def clock(minutes):
    return f'{minutes // 60:02d}:{minutes % 60:02d}'


def main():
    with open('bookings.csv', encoding='utf-8') as f:
        lines = f.read().splitlines()

    rooms = {}
    invalid = 0
    for line in lines[1:]:
        fields = line.split(',')
        if len(fields) != 3:
            invalid += 1
            continue
        room, start_text, end_text = fields
        start = parse_time(start_text)
        end = parse_time(end_text)
        if start is None or end is None or end <= start:
            invalid += 1
            continue
        rooms.setdefault(room, []).append((start, end))

    day_start = 9 * 60
    day_end = 18 * 60
    for room in sorted(rooms):
        merged = []
        for start, end in sorted(rooms[room]):
            if merged and start <= merged[-1][1]:
                if end > merged[-1][1]:
                    merged[-1][1] = end
            else:
                merged.append([start, end])

        busy = sum(end - start for start, end in merged)

        best_gap = None
        best_length = 0
        cursor = day_start
        for start, end in merged:
            start = max(start, day_start)
            end = min(end, day_end)
            if start > cursor and start - cursor > best_length:
                best_gap = (cursor, start)
                best_length = start - cursor
            cursor = max(cursor, end)
        if day_end > cursor and day_end - cursor > best_length:
            best_gap = (cursor, day_end)
            best_length = day_end - cursor

        spans = ' '.join(f'{clock(start)}-{clock(end)}' for start, end in merged)
        if best_gap is None:
            gap = 'none'
        else:
            gap = f'{clock(best_gap[0])}-{clock(best_gap[1])}'
        print(f'{room}: {spans} busy={busy} gap={gap}')

    print(f'invalid={invalid}')


main()
