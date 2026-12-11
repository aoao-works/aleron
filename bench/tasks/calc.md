# Task: calc — evaluate arithmetic

File (in the working directory; a copy is in `bench/data/calc/`): `exprs.txt`, one expression per line: whole numbers,
`+ - * /`, unary minus (also repeated: `--3`), parentheses, spaces. `*` and `/` bind more strongly than `+` and `-`, unary
minus more strongly than those; operators of one strength go from left to right. `/` is division rounded down (`-7/2` is -4).

For each line print `<line number>: <value>`, or `<line number>: syntax error` if it is not an expression as described
(this includes an empty line), or `<line number>: division by zero`. A syntax error anywhere in the line comes first.

Last line: `sum <sum of all values>`.

Pass: the output is exactly right.
