# Task: cache — three kinds of cache

File (in the working directory; a copy is in `bench/data/cache/`): `commands.txt`, one command per line:

- `new <cache> <lru|fifo|lfu> <capacity>`: a new empty cache (it replaces an old one of that name). Prints nothing.
- `put <cache> <key> <value>`: stores a value. Prints nothing. When the key is new and the cache is full, one entry is thrown out first:
  - `lru`: the one whose last use is longest ago
  - `fifo`: the one that was stored first
  - `lfu`: the one with the fewest uses; of those, the one whose last use is longest ago
- `get <cache> <key>`: prints the value, or `miss`
- `drop <cache> <key>`: removes an entry; prints `dropped`, or `miss` when there is none
- `keys <cache>`: prints the keys in alphabetical order joined by `,`, or `empty`
- `stats <cache>`: prints `<cache> hits <n> misses <n> thrown out <n> rate <hits as a percentage of all gets, one decimal, as Python's `.1f` writes it>%` (0.0% before the first get)

A `put` (also of a key that is already there, which gets the new value) and a `get` that finds its key are each one use of the key. A
put of a key that is already there does not change when it was stored. An entry that leaves the cache takes its uses with it. Only
`get` counts hits and misses, and only a `put` throws out. A command for a cache that does not exist prints `no cache <cache>`.
Values have no spaces. All lines are valid.

Pass: the output is exactly right.
