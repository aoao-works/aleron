# Task: trains — the earliest arrival

Files (in the working directory; copies are in `bench/data/trains/`): `trains.txt`, one train per line: `<from> <to> <departure>
<arrival>` with times as `hh:mm` (all on one day), and `trips.txt`, one trip per line: `<from> <to> <time>`.

For each trip find the earliest possible arrival when the traveller is at `<from>` at `<time>`. The first train may leave at that very minute;
to change to another train takes at least 4 minutes (in by 10:00, out at 10:04 or later). Of the ways with the earliest
arrival take the one with the fewest trains.

Print one line per trip: `<from> -> <to>: <arrival> (<n> trains, <minutes from the time of the trip to the arrival> min)`, with
`1 train` for one; or `<from> -> <to>: no way`. A trip from a station to itself arrives at once, with 0 trains. Then
`mean <mean of the minutes over the trips that have a way, one decimal>`, then `busiest <the station where most trains depart> (<how
many>)` (ties: the first in alphabetical order).

Pass: the output is exactly right.
