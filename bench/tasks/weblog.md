# Task: weblog — a web server's log

File (in the working directory; a copy is in `bench/data/weblog/`): `access.log`, one request per line:
`<address> - - [<dd>/<Mon>/<yyyy>:<hh>:<mm>:<ss> +0000] "<METHOD> <path> HTTP/1.1" <status> <bytes>`, with `-` for bytes when nothing was
sent. The lines are in the order of time. Lines that do not look like this are malformed and skipped. A path may end in `?` and
a query, which is not part of the path.

Print:

- `requests <n> malformed <n>`
- `status 2xx <n> 3xx <n> 4xx <n> 5xx <n>`
- `sent <bytes of all requests> bytes`
- the 5 paths with the most requests, one per line: `<path> <requests> <mean bytes per request, one decimal, as Python's `.1f` writes it>` (ties: the path that comes first in
  alphabetical order; `-` counts as 0 bytes)
- `most errors <address> <n>`: the address with the most 4xx and 5xx answers (ties: the one seen first in the log)
- `busiest hour <yyyy-mm-dd hh>:00 <requests>` (ties: the earliest)
- `sessions <n> longest <seconds> s by <address>`: the requests of one address belong to one session while no two that follow each other are more
  than 30 minutes apart. The length of a session is the time from its first to its last request (ties: the session that
  began first).

Pass: the output is exactly right.
