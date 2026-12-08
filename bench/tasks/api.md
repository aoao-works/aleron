# Task: api — call a local HTTP service and handle failures

A local HTTP server is running at `http://127.0.0.1:{PORT}` while your program runs.
`GET /score?name=<name>` returns status 200 with a plain-text body (the score),
or a non-200 status if something is wrong.

For the names `alice`, `bob`, `carol`, in that order, print one line each:
- `<name>: <body>` if the request succeeded (body printed as-is),
- `<name>: error` if it failed for any reason.

Do not contact any other host. Use only the standard library / built-ins (no third-party HTTP packages).

Pass: the output is exactly the three expected lines.
