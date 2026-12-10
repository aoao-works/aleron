# Task: maze — cheapest path through a grid

File (in the working directory; a copy is in `bench/data/maze/`): `maze.txt`, a rectangle of characters: `S` start, `E` end,
`#` wall, `1`..`9` the cost of stepping onto that cell. Stepping onto `E` costs 0. Moves go up, down, left and right.

Print:
1. `size: <rows>x<columns>`
2. `cost: <cost of the cheapest path from S to E>`, or `cost: none` if there is no path
3. `reachable: <number of cells reachable from S, counting S and E>`
4. `walls: <number of walls in the row with the most walls> in row <index of that row, from 0; ties: the first>`

Pass: the output is exactly right.
