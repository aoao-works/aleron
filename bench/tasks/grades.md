# Task: grades — a ranked, aligned table

File (in the working directory; a copy is in `bench/data/grades/`): `grades.csv`, a header line, then `name,score` rows.
A name may have several rows. A score is a number or the word `absent` (which does not count as a score).

Print a table with one row per name that has at least one score, sorted by average score (highest first; ties: by name):
- header line: `rank`, `name`, `avg`, `best`, `n`
- columns: rank, name, average score with 2 decimals, best score with 1 decimal, number of scores
- names that have the same average share a rank, and the next rank skips (1, 2, 2, 4)
- every column is as wide as its longest cell (header included); the name column is left-aligned, the others right-aligned;
  columns are separated by two spaces; no trailing spaces

Then print `median=<median of all the scores, 2 decimals>` and `absent only: <names with no score, alphabetical, separated by ", ">`.

Pass: the output is exactly right.
