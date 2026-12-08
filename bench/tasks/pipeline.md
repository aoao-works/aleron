# Task: pipeline — two-stage HTTP lookups with retry and per-stage error reporting

A local HTTP server runs at `http://127.0.0.1:{PORT}` while your program runs. Endpoints:
- `GET /user?id=<int>` → 200 with the user's name as plain text, or a non-200 status if there is no such user.
- `GET /score?name=<name>` → 200 with the score as plain text, or a non-200 status on failure.
  This endpoint is flaky: a request may fail transiently and succeed when repeated.

For each id 1, 2, 3, 4 (in order), print exactly one line:
- `id <n>: no user` if the user lookup fails (do not retry user lookups);
- otherwise look up the score, making at most 2 requests (retry once if the first fails):
  - `id <n>: <name> <score>` on success,
  - `id <n>: <name> no score` if both requests fail.

Do not contact any other host. Use only the standard library / built-ins (no third-party HTTP packages).

Pass: the output is exactly the four expected lines.
