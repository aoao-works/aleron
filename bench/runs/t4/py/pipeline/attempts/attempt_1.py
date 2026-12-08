import urllib.request
import urllib.parse
import urllib.error

BASE = "http://127.0.0.1:8785"
TIMEOUT = 10


def fetch(path, params):
    url = BASE + path + "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as resp:
            if resp.status != 200:
                return None
            return resp.read().decode("utf-8").strip()
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError):
        return None


def get_user(uid):
    return fetch("/user", {"id": uid})


def get_score(name):
    # At most 2 requests: first attempt plus one retry.
    for _ in range(2):
        score = fetch("/score", {"name": name})
        if score is not None:
            return score
    return None


def main():
    for uid in range(1, 5):
        name = get_user(uid)
        if not name:
            print(f"id {uid}: no user")
            continue
        score = get_score(name)
        if score is None:
            print(f"id {uid}: {name} no score")
        else:
            print(f"id {uid}: {name} {score}")


if __name__ == "__main__":
    main()
