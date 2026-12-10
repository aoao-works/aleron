# Task: diffcsv — what changed between two tables

Files (in the working directory; copies are in `bench/data/diffcsv/`): `old.csv` and `new.csv`. The first line names the columns; a field may be in double quotes and
then contain commas (and `""` for a quote). Both have a column `id`, whose values are whole numbers and differ from row to row; the other columns may be
in another order, and each file may have columns that the other one lacks.

Two fields are equal when the texts are equal after stripping spaces at both ends, or when both are numbers of the same value (`3.5` and `3.50`).

Print, ids always from small to large as numbers:

- `columns added: <names>` and `columns removed: <names>`: in the order of the file that has them, joined by `, `, or `none`
- `- <id>` for each id that only the old file has, then `+ <id>` for each id that only the new file has
- `* <id>: <column> <old> -> <new>; ...` for each id in both with fields that differ, in the columns that both files have, in the order of the old file; the values
  stripped, and `(empty)` for an empty one
- `same <n>`: how many ids are in both without any difference
- for each column in both files but `id`, in the order of the old file: `<column> changed <n>`; if at least one of the changes is from a number to a number,
  followed by ` mean <mean of new − old over those changes, with sign, two decimals>` (as `+1.50` or `-0.25`)

Pass: the output is exactly right.
