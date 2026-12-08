# Typed HTTP APIs

```aileron
api Scores at "http://127.0.0.1:8000" {
  get score(name: Str) -> Result[Str, Str] = "/score"   // GET /score?name=...
}
fn fetch(n) { Scores.score(name=n) }       // effect net("127.0.0.1") is inferred
```
Like `http_get`: non-2xx or network failure → `err(message)`; arguments go in the query string; `ok` holds the body.
