import urllib.request
for name in ["alice", "bob", "carol"]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:8765/score?name={name}", timeout=10) as r:
            print(f"{name}: {r.read().decode()}")
    except Exception:
        print(f"{name}: error")
