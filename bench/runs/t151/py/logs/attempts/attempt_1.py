import re
from collections import defaultdict

GOOD_LINE = re.compile(r'([01][0-9]|2[0-3]):([0-5][0-9]) (INFO|WARN|ERROR) ([^ ]+) ([0-9]+)')


def main():
    with open('app.txt', encoding='utf-8') as f:
        lines = f.read().splitlines()

    good = 0
    bad = 0
    level_counts = {'ERROR': 0, 'INFO': 0, 'WARN': 0}
    service_sum = defaultdict(int)
    service_count = defaultdict(int)
    service_max = {}
    error_hours = defaultdict(int)

    for line in lines:
        match = GOOD_LINE.fullmatch(line)
        if match is None:
            bad += 1
            continue
        good += 1
        hour, minute, level, service, ms_text = match.groups()
        ms = int(ms_text)
        level_counts[level] += 1
        service_sum[service] += ms
        service_count[service] += 1
        if service not in service_max or ms > service_max[service]:
            service_max[service] = ms
        if level == 'ERROR':
            error_hours[hour] += 1

    print(f'lines={good} bad={bad}')
    for level in sorted(level_counts):
        print(f'{level} {level_counts[level]}')

    services = sorted(service_sum, key=lambda s: (-(service_sum[s] / service_count[s]), s))
    for service in services:
        average = service_sum[service] / service_count[service]
        print(f'{service} avg={average:.1f} max={service_max[service]}')

    worst = None
    for hour in sorted(error_hours):
        if worst is None or error_hours[hour] > error_hours[worst]:
            worst = hour
    if worst is None:
        print('worst_hour=none errors=0')
    else:
        print(f'worst_hour={worst} errors={error_hours[worst]}')


main()
