# Task: stock — profit, first in first out

File (in the working directory; a copy is in `bench/data/stock/`): `moves.csv`, a header line, then `item,kind,qty,price`,
where kind is `buy` or `sell`, qty is a whole number and price is the price of one piece.

Go through the moves in order. A `buy` adds pieces to the stock of the item. A `sell` takes the pieces that were bought
first; its profit is the money received minus what those pieces cost. A `sell` of more pieces than the item has in stock
is refused: it changes nothing.

Print one line per item that was ever bought, in alphabetical order: the item in a column of 8 characters (left-aligned),
the pieces left in a column of 5 (right-aligned), and its total profit in a column of 10 (right-aligned, two decimals).
Nothing between the columns. Then `refused <number of refused sells>` and `best <item with the highest profit>`.

Pass: the output is exactly right.
