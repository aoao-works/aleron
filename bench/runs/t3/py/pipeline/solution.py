import urllib.request
import urllib.parse

BASE = "http://127.0.0.1:8775"


def get(path, params):
    url = BASE + path + "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            if resp.status != 200:
                return None
            return resp.read().decode("utf-8").strip()
    except Exception:
        return None


def main():
    for i in (1, 2, 3, 4):
        name = get("/user", {"id": i})
        if name is None:
            print(f"id {i}: no user")
            continue
        score = None
        for _ in range(2):
            score = get("/score", {"name": name})
            if score is not None:
                break
        if score is None:
            print(f"id {i}: {name} no score")
        else:
            print(f"id {i}: {name} {score}")


if __name__ == "__main__":
    main()
