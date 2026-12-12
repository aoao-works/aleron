import subprocess, sys, time, os, pathlib, tiktoken, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
R = pathlib.Path(__file__).resolve().parents[2]; B = R/"bench"
enc = tiktoken.get_encoding("o200k_base")
hits = {}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        code, body = 404, "none"
        if u.path == "/user" and q.get("id") in ("1","2","4"): code, body = 200, {"1":"alice","2":"bob","4":"dave"}[q["id"]]
        if u.path == "/score":
            hits[q["name"]] = hits.get(q["name"], 0) + 1
            if q["name"] in ("alice","bob"): code, body = 200, "9"+str(len(q["name"]))
        self.send_response(code); self.end_headers(); self.wfile.write(body.encode())
threading.Thread(target=ThreadingHTTPServer(("127.0.0.1",8765),H).serve_forever, daemon=True).start()
env = {**os.environ, "PYTHONPATH": str(R), "PYTHONIOENCODING": "utf-8"}
def run(cmd, cwd):
    t = time.perf_counter(); p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, encoding="utf-8", timeout=300)
    return time.perf_counter()-t, p.returncode, p.stdout.strip(), p.stderr.strip()
P=A=O=0; tp=ta=0
for a in sorted((B/"reference/short").glob("*.ale")):
    if sys.argv[1:] and a.stem not in sys.argv[1:]: continue
    p = B/"reference/py"/(a.stem+".py"); old = B/"reference/aleron"/a.name
    n = lambda f: len(enc.encode(f.read_text(encoding="utf-8"))) if f.exists() else 0
    x, y, o = n(p), n(a), n(old); P+=x; A+=y; O+=o
    d = B/"data"/a.stem; cwd = d if d.exists() else B
    r1 = run([sys.executable, str(p)], cwd); r2 = run([sys.executable, "-m", "aleron", "run", "--allow-net", "127.0.0.1", str(a)], cwd)
    tp += r1[0]; ta += r2[0]
    print(f"{a.stem:11} tok py {x:5} ale {y:5} (old {o:5}) {y/x-1:+.0%}  time py {r1[0]:6.2f} ale {r2[0]:6.2f}  rc {r1[1]} {r2[1]}")
    L = lambda s: " | ".join(s.splitlines()[-3:])[:150]
    print("    py :", L(r1[2]) if not r1[1] else r1[3][-200:]); print("    ale:", L(r2[2]) if not r2[1] else r2[2][-300:]+r2[3][-300:], flush=True)
print("TOTAL", P, A, f"{A/P-1:+.1%}", "old", O, "time", round(tp,2), round(ta,2))
