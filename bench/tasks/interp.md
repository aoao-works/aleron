# Task: interp — run a small language

File (in the working directory; a copy is in `bench/data/interp/`): `program.txt`, a program of this language, one statement per line. Spaces at the
start of a line mean nothing; empty lines and lines starting with `#` are skipped.

    x = <expression>            gives a variable a value (inside a function: a variable of that call)
    print <expression>, ...     prints the values separated by one space
    if <expression>             the lines up to `else` or `end` run if the value is not 0
    else                        (there may be no else)
    end
    while <expression>          the lines up to `end` run as long as the value is not 0
    end
    def <name>(<a>, <b>, ...)   a function, up to its `end`; all functions stand at the top level
    end
    return <expression>
    <expression>                for a call alone on a line

Expressions: whole numbers, variables, calls `f(1, x)`, `( )`, unary `-`, `* / %` (bind tighter), `+ -`, then comparisons `< <= > >= == !=` (1 or 0; at
most one in a row), then `and`, then `or` (1 or 0; the right side is not computed when the left side decides). `/` rounds down
and `%` is the remainder that goes with it (as `//` and `%` of Python). A function that ends without `return` gives 0. In a function only its parameters and
its own variables can be seen. A function may be called before the line where it is defined.

When something fails, the program prints `line <n>: <reason>` (n counts all lines of the file from 1; the line of the statement that failed; in a function, the
line inside it) and stops:

- `no variable <name>`, `no function <name>`, `<name> takes <n> arguments` (a call with another number of them), `division by zero`

`program.txt` has no other faults.

Pass: the output is exactly right.
