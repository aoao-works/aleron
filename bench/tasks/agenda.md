# Task: agenda — events that repeat

File (in the working directory; a copy is in `bench/data/agenda/`): `events.txt`, one event per line: `<yyyy-mm-dd> <hh:mm> <minutes> <repeat> <title>`. The title may have
spaces. `<repeat>` is `once`, `daily:<n>`, `weekly:<n>`, `monthly:<n>` or `workdays:<n>`: the event takes place n times in all, the first time on its date, then

- `daily`, `weekly`: every day, or every 7 days
- `workdays`: on every Monday to Friday (the date of the first is one of them)
- `monthly`: on the same day of each following month; a month that does not have that day is skipped (and not counted)

An event may go on past midnight. Empty lines and lines starting with `#` are skipped.

Print, for the days from 2024-02-26 to 2024-03-10 only:

- for each day with events that start on it: `<yyyy-mm-dd> <Mon|Tue|Wed|Thu|Fri|Sat|Sun>`, then its events, `  <hh:mm>-<hh:mm> <title>`, in the order of their start, then
  of the title
- then `conflicts:`, and each pair of events that start in these days and overlap (one starts before the other ends, and both last at least a minute), `  <yyyy-mm-dd> <hh:mm>
  <title> / <title>`: the time is when the later of the two starts, the event that starts first comes first (same start: in the order of the
  title); sorted by that time, then by the two titles; or `  none`
- then `busy <h>h<mm>m`: the minutes of these events in all, each minute counted once even if several events fill it; and `longest free <h>h<mm>m`: the longest time
  from the end of one busy stretch to the start of the next

Pass: the output is exactly right.
