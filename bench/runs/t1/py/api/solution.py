import http.client
import sys
import urllib.parse

HOST = "127.0.0.1"
PORT = 8765
TIMEOUT = 5.0


def fetch(name):
    conn = None
    try:
        # http.client: no proxies, no redirect following -> only talks to 127.0.0.1
        conn = http.client.HTTPConnection(HOST, PORT, timeout=TIMEOUT)
        path = "/score?" + urllib.parse.urlencode({"name": name})
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            return None
        return body.decode("utf-8")
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def main():
    out = []
    for name in ("alice", "bob", "carol"):
        body = fetch(name)
        out.append(f"{name}: error" if body is None else f"{name}: {body}")
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
