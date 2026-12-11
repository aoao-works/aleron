# Task: spans — merge room bookings

File (in the working directory; a copy is in `bench/data/spans/`): `bookings.csv`, a header line, then `room,start,end` with
times as `HH:MM`. Rows that do not have three fields, have a time that is not `HH:MM`, or end at or before their start
are invalid. All valid bookings lie between 09:00 and 18:00. Bookings of a room may overlap or touch.

For each room in alphabetical order: merge overlapping and touching bookings, then print
`<room>: <merged spans as HH:MM-HH:MM, in order, separated by a space> busy=<total minutes> gap=<HH:MM-HH:MM>`
where gap is the longest free time between 09:00 and 18:00 (ties: the earliest; `none` if there is no free time).

Last line: `invalid=<number of invalid rows>`.

Pass: the output is exactly right.
