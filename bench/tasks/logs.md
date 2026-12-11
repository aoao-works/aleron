# Task: logs — summarize a log file

File (in the working directory; a copy is in `bench/data/logs/`): `app.txt`. A good line has exactly four fields separated
by spaces: `<HH:MM> <LEVEL> <service> <milliseconds>`, where HH is 00..23, MM is 00..59, LEVEL is `INFO`, `WARN` or
`ERROR`, and milliseconds is a whole number. Every other line (empty ones too) is bad.

Print, in this order:
1. `lines=<good> bad=<bad>`
2. one line per level, in alphabetical order: `<LEVEL> <count>`
3. one line per service, the slowest average first (ties: alphabetical): `<service> avg=<average ms, 1 decimal> max=<largest ms>`
4. `worst_hour=<HH> errors=<n>`: the hour with the most `ERROR` lines (ties: the earliest hour)

Pass: the output is exactly right.
