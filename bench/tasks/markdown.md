# Task: markdown — Markdown to HTML

File (in the working directory; a copy is in `bench/data/markdown/`): `doc.md`. Print it as HTML, one block after the other, with no empty lines between them.

Blocks (they are separated by empty lines, or by the start of another kind of block):

- a line starting with one to three `#` and a space: `<h1>...</h1>` to `<h3>...</h3>`
- lines starting with `- `: `<ul>`, one line `<li>...</li>` each, `</ul>`; lines starting with a number, a dot and a space: the same with `<ol>`.
  A line that starts with two spaces and belongs to no other block goes on with the list item above it: it is joined to it with one
  space.
- lines starting with `> `: `<blockquote>` + the lines, joined with one space + `</blockquote>` (on one line)
- a line of three backticks, then any lines up to the next such line: `<pre>`, the lines as they are (empty ones too), `</pre>`, each on its own line
- a line of three or more `-` and nothing else: `<hr>`
- any other lines: `<p>` + the lines, stripped and joined with one space + `</p>`

In every text `&`, `<` and `>` become `&amp;`, `&lt;` and `&gt;`. In all blocks but code blocks also:

- `` `code` `` becomes `<code>code</code>`, and nothing else is changed inside it
- `**bold**` becomes `<b>bold</b>`; then `*slanted*` becomes `<i>slanted</i>`
- `[text](address)` becomes `<a href="address">text</a>`

Pass: the output is exactly right.
