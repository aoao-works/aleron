# Task: routes — the shortest round trip

File (in the working directory; a copy is in `bench/data/routes/`): `cities.txt`, one city per line: `<name> <x> <y>` (whole numbers). There are 13 cities.

The distance of two cities is the straight line between them, rounded to the nearest whole number.

Print three lines:

1. `best <length>: <names joined by " ">`: the shortest round trip that starts in the first city of the file, visits every other city once and goes back to
   the start (which is named only once, at the beginning). If several trips are the shortest, take the one whose list of names comes first in
   alphabetical order.
2. `nearest <length>: <names>`: the trip that always goes on to the nearest city that is left (ties: the first in alphabetical order)
3. `saved <how much shorter the best trip is, in percent of the nearest trip, one decimal, as Python's `.1f` writes it>%, longest leg <a>-<b> <length>`: the longest leg of the best trip,
   with its cities in the order of the trip (ties: the first on the trip; the way back to the start counts too)

The program must finish in less than a minute (trying all orders would take hours; keep the best way to each city for each
set of visited cities).

Pass: the output is exactly right.
