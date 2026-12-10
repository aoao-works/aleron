# Task: schema — check records against a description

Files (in the working directory; copies are in `bench/data/schema/`): `records.json`, a list of records, and `schema.json`, what each record should look like. A
description is an object with a `type`:

- `string`: may have `pattern` (a regular expression that the whole text must match) and `enum` (the texts that are allowed)
- `integer`, `number`: may have `min` and `max`. An integer is also a number; 3.0 is not an integer; true and false are neither.
- `boolean`
- `list`: may have `items` (the description of each item) and `maxItems`
- `object`: has `fields`, from names to descriptions; a description there may have `"optional": true`

A value null is a value like any other, and fits none of the types.

For each record print its faults, one per line, `record <k><path>: <fault>` (k counts from 0; the path is `.name` for a field and `[i]` for an item, e.g.
`record 3.tags[0]`), in this order: the faults of a value before those of its parts; fields in the order of the schema, then fields that the schema does
not name in the order of the record; items from first to last. The faults:

- `expected <type>` (then nothing more is said about this value)
- `does not match <pattern>`, then `not one of <the allowed texts joined by "|">`
- `below <min>` or `above <max>` (the limit as it stands in the file)
- `more than <maxItems> items`
- `missing` for a field that is not optional and not there; `unknown field` for one that the schema does not name

Then `<n> of <m> records are fine, <faults> faults`, and then the 3 most frequent faulty field names (the last `.name` of the path), one per line,
`<name> <faults>` (ties: in alphabetical order).

Pass: the output is exactly right.
