# Task: vote — ranked-choice election

File (in the working directory; a copy is in `bench/data/vote/`): `ballots.txt`, one ballot per line: names in order of
preference, separated by `>`, for example `Kim>Ito>Moss`. A ballot need not name everyone.

Count in rounds. In each round a ballot counts for the first name on it that is not eliminated yet; a ballot with no such
name left is exhausted. Print the round as `round <k>: <name> <votes>, <name> <votes>, ... exhausted <n>`, all names that
are not eliminated (also with 0 votes), by votes from high to low, ties in alphabetical order.
If the first one has more than half of the votes counted in this round, it wins; otherwise the name with the fewest votes
(ties: the one later in the alphabet) is eliminated, and the next round begins.

Last line: `winner <name> in round <k>`.

Pass: the output is exactly right.
