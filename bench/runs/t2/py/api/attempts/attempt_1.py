import urllib.request
import urllib.parse
import urllib.error

BASE = "http://127.0.0.1:8765"


def fetch(name):
    url = BASE + "/score?" + urllib.parse.urlencode({"name": name})
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            if resp.status != 200:
                return None
            return resp.read().decode("utf-8")
    except Exception:
        return None


def main():
    for name in ["alice", "bob", "carol"]:
        body = fetch(name)
        if body is None:
            print(f"{name}: error")
        else:
            print(f"{name}: {body}")


if __name__ == "__main__":
    main()
