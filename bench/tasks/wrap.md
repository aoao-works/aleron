# Task: wrap — fill paragraphs

File (in the working directory; a copy is in `bench/data/wrap/`): `text.txt`. Paragraphs are separated by one or more empty
lines; the line breaks inside a paragraph mean nothing.

Print each paragraph refilled: as many words on a line as fit in 40 characters, one space between words. Put one empty line
between paragraphs. Every printed line of text (not the empty ones) starts with its number, counted through the whole text,
in a column of 3 (right-aligned), then `| `; these 5 characters are not part of the 40.

Then an empty line, then the five most frequent words, one per line as `<word> <count>`, by count from high to low, ties in
alphabetical order. For counting, take the words without `.`, `,` and `;` and without case.

Last line: `longest <word>`: the longest of those words (ties: the first in alphabetical order).

Pass: the output is exactly right.
