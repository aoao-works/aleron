import re

LINE = re.compile(r'([01][0-9]|2[0-3]):([0-5][0-9]) (INFO|WARN|ERROR) (\S+) ([0-9]+)')


def main():
    with open('app.txt', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()

    good = 0
    bad = 0
    levels = {'INFO': 0, 'WARN': 0, 'ERROR': 0}
    total = {}
    count = {}
    biggest = {}
    error_hours = {}

    for line in lines:
        m = LINE.fullmatch(line)
        if m is None:
            bad += 1
            continue
        hh, mm, level, service, ms_text = m.groups()
        ms = int(ms_text)
        good += 1
        levels[level] += 1
        total[service] = total.get(service, 0) + ms
        count[service] = count.get(service, 0) + 1
        biggest[service] = max(biggest.get(service, ms), ms)
        if level == 'ERROR':
            error_hours[hh] = error_hours.get(hh, 0) + 1

    print(f'lines={good} bad={bad}')
    for level in sorted(levels):
        print(f'{level} {levels[level]}')

    services = sorted(total, key=lambda s: (-(total[s] / count[s]), s))
    for s in services:
        avg = total[s] / count[s]
        print(f'{s} avg={avg:.1f} max={biggest[s]}')

    if error_hours:
        hour, errors = max(error_hours.items(), key=lambda kv: (kv[1], -int(kv[0])))
        print(f'worst_hour={hour} errors={errors}')
    else:
        print('worst_hour=none errors=0')


main()
