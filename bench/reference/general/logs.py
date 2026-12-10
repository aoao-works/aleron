from collections import defaultdict


def parse(line):
    f = line.split()
    if len(f) != 4 or len(f[0]) != 5 or f[0][2] != ":" or f[1] not in ("INFO", "WARN", "ERROR"):
        return None
    hh, mm = f[0][:2], f[0][3:]
    if not (hh.isdigit() and mm.isdigit() and f[3].isdigit() and int(hh) < 24 and int(mm) < 60):
        return None
    return hh, f[1], f[2], int(f[3])


good = bad = 0
levels, times, errors = defaultdict(int), defaultdict(list), defaultdict(int)
for line in open("app.txt", encoding="utf-8").read().splitlines():
    p = parse(line)
    if p is None:
        bad += 1
        continue
    good += 1
    hh, level, service, ms = p
    levels[level] += 1
    times[service].append(ms)
    if level == "ERROR":
        errors[hh] += 1
print(f"lines={good} bad={bad}")
for k in sorted(levels):
    print(k, levels[k])
for s, t in sorted(times.items(), key=lambda kv: (-sum(kv[1]) / len(kv[1]), kv[0])):
    print(f"{s} avg={sum(t) / len(t):.1f} max={max(t)}")
h, n = min(errors.items(), key=lambda kv: (-kv[1], kv[0]))
print(f"worst_hour={h} errors={n}")
