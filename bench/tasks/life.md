# Task: life — cells on a torus

File (in the working directory; a copy is in `bench/data/life/`): `grid.txt`, a rectangle of `#` (live) and `.` (dead).
Conway's Game of Life: in each step, a live cell with 2 or 3 live neighbours (of the 8 around it) stays alive, a dead cell
with exactly 3 becomes alive, and every other cell is dead. The grid wraps around: the left edge borders the right edge,
the top edge the bottom edge.

Run until the grid is equal to an earlier one (the grid in the file is step 0), or for 300 steps. Print the last grid,
then `live <number of live cells>`, then `step <s> repeats step <t>` or `no repeat`, then `most <n> at step <s>`:
the largest number of live cells seen at any step, and the first step that had it.

Pass: the output is exactly right.
