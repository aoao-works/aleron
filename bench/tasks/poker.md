# Task: poker — who wins

File (in the working directory; a copy is in `bench/data/poker/`): `hands.txt`, one game per line: hands separated by ` | `,
each hand `<player>: <five cards>`, for example `Ann: 10H QS 2D 2C AH | Bo: ...`. A card is its rank (2 to 10, J, Q, K, A) and
its suit (S, H, D, C).

From best to worst a hand is: `straight flush` (a straight and a flush), `four` (of one rank), `full house` (three of one rank and two of
another), `flush` (all of one suit), `straight` (five ranks in a row; the ace is above the king, but may also be below the two, and
then counts as 1), `three`, `two pairs`, `pair`, `high card`. Between hands of the same kind, compare the ranks: those that
occur most often in the hand first, and among equally frequent ones the highest first.

Print one line per game: `<number from 1>: <winner> with <kind>`, or if several are equally best
`<number>: tie of <names in alphabetical order, separated by ", "> with <kind>`. Then one empty line, then one line per player by
games won (a tie wins for nobody), from high to low, ties in alphabetical order: the name in a column of 6 (left-aligned) and the games won in a
column of 3 (right-aligned). All players are listed, also with 0.

Pass: the output is exactly right.
