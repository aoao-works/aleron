# Task: sudoku — solve puzzles

File (in the working directory; a copy is in `bench/data/sudoku/`): `puzzles.txt`, 9×9 Sudoku puzzles separated by empty lines, each 9 lines of 9
characters: a digit, or `.` for an empty cell.

For each puzzle print `puzzle <k>: <given digits> given, ` (k counts from 1) followed by

- `wrong <what>` if it is not a puzzle: `lines` when it does not have 9 lines of 9 characters that are all 1 to 9 or `.`, or `clash` when some digit stands twice
  in a row, a column or a 3×3 box. (For `lines`, the given digits are the characters 1 to 9.)
- `no solution` if there is none
- `several solutions` if there is more than one
- `solved <the first line of the solution> <sum of the digits on the two diagonals; the middle counts once>` otherwise

At the end print `<n> of <m> solved`.

The program must finish in less than a minute (some puzzles are hard: always go on with the empty cell that has the fewest
digits left).

Pass: the output is exactly right.
