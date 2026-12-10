# Task: changes — compare two texts

Files (in the working directory; copies are in `bench/data/changes/`): `old.txt` and `new.txt`.

Compare them line by line so that as many lines as possible are common to both (in the same order). Walk both texts from the top:
if the current lines are equal, keep the line; otherwise, if leaving out the old line allows at least as many common lines in
the rest as leaving out the new line, the old line is removed; otherwise the new line is added. What remains of one text when
the other one ends is removed or added.

Print the walk, one line each: `  <line>` for a kept line, `- <line>` for a removed one and `+ <line>` for an added one. But of
each run of more than 4 kept lines print only the first two and the last two, with `  ... <n> lines` between them, where n is the number left
out. Then an empty line, then `<a> added, <r> removed, <k> kept`.

Pass: the output is exactly right.
