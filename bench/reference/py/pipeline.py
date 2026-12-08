import urllib.request
from urllib.parse import urlencode
BASE = "http://127.0.0.1:8765"

def get(path, **params):
    try:
        with urllib.request.urlopen(f"{BASE}{path}?{urlencode(params)}", timeout=10) as r:
            return r.read().decode()
    except Exception:
        return None

for i in range(1, 5):
    name = get("/user", id=i)
    if name is None:
        print(f"id {i}: no user"); continue
    score = get("/score", name=name)
    if score is None:
        score = get("/score", name=name)
    print(f"id {i}: {name} {score}" if score is not None else f"id {i}: {name} no score")
