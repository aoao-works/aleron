# Task: sheet — a small spreadsheet

File (in the working directory; a copy is in `bench/data/sheet/`): `cells.txt`, one cell per line: `<cell> = <formula>`, for
example `B12 = 3 + A1 * C2 - 4`. A cell's name is one letter and a row number. A formula is made of whole numbers (0 or
more) and cell names with `+`, `-` and `*` between them (`*` before `+` and `-`, as usual), always with spaces around the
operators. A cell that is used but not in the file is 0. A cell that needs its own value, directly or through other cells,
is an error, and so is every cell that needs the value of an error.

Print every cell of the file as `<cell> <value>` (or `<cell> error`), by letter, then by row number (A2 before A10). Then
`sum <sum of all values that are not errors>`, then `errors <number of errors>`, then `unused <the cells of the file that no
formula uses, in the same order, separated by spaces>`.

Pass: the output is exactly right.
