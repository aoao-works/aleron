"""How many bugs are found before running? The same kinds of random mistakes in the 13 general programs, in Python
(checked by pyflakes) and in Aleron (`aleron check`).

A mutant that still prints the right thing has no bug and is left out. Of the rest:
  static   reported before running       crash   stopped with an error while running
  wrong    ran to the end with a wrong output: nobody notices       hang   did not end in 10 s

    python bench/general/mutate.py [--n MUTANTS_PER_KIND_AND_PROGRAM] [--seed S]
"""
import argparse
import collections
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

KW = set("""if else elif for in while def return and or not true false True False break continue let var fn match
struct enum ok err lambda import from class try except None pass with as uses with_ del assert is raise yield""".split())
TOK = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|(#[^\n]*)|([A-Za-z_]\w*)|(\d+\.\d+|\d+)|(\*\*|//|<=|>=|==|!=|\+=|-=|\S)|(\s+)')


def toks(src):
    """[(kind, text, start)]; kind: str com id num op ws"""
    names = ("str", "com", "id", "num", "op", "ws")
    return [(names[m.lastindex - 1], m.group(0), m.start()) for m in TOK.finditer(src)]


def put(src, at, n, new):
    return src[:at] + new + src[at + n:]


def ids(ts):
    return [t for t in ts if t[0] == "id" and t[1] not in KW and len(t[1]) > 1]


def typo(src, ts, rnd):
    k, t, at = rnd.choice(ids(ts))
    i = rnd.randrange(len(t))
    return put(src, at, len(t), t[:i] + t[i + 1:] if rnd.random() < .5 and len(t) > 2 else t[:i] + t[i] + t[i:])


def wrong_name(src, ts, rnd):
    names = [t for t in ts if t[0] == "id" and t[1] not in KW]
    k, t, at = rnd.choice(names)
    other = rnd.choice([x[1] for x in names if x[1] != t])
    return put(src, at, len(t), other)


def calls(src):
    """(start of the arguments, [argument spans]) of each call with at least one argument"""
    out = []
    for m in re.finditer(r"[A-Za-z_]\w*\(", src):
        if src[max(0, m.start() - 4):m.start()] in ("def ", "uct "):
            continue
        i, depth, start, spans, quote = m.end(), 1, m.end(), [], None
        while i < len(src) and depth:
            c = src[i]
            if quote:
                quote = None if c == quote else quote
            elif c in "\"'":
                quote = c
            elif c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
                if not depth:
                    spans.append((start, i))
            elif c == "," and depth == 1:
                spans.append((start, i))
                start = i + 1
            elif c == "\n":
                break
            i += 1
        if not depth and spans and src[spans[0][0]:spans[0][1]].strip():
            out.append(spans)
    return out


def drop_arg(src, ts, rnd):
    spans = rnd.choice(calls(src))
    k = rnd.randrange(len(spans))
    args = [src[a:b].strip() for j, (a, b) in enumerate(spans) if j != k]
    return src[:spans[0][0]] + ", ".join(args) + src[spans[-1][1]:]


def swap_args(src, ts, rnd):
    two = [c for c in calls(src) if len(c) > 1]
    if not two:
        return None
    spans = rnd.choice(two)
    k = rnd.randrange(len(spans) - 1)
    args = [src[a:b].strip() for a, b in spans]
    args[k], args[k + 1] = args[k + 1], args[k]
    return src[:spans[0][0]] + ", ".join(args) + src[spans[-1][1]:]


def wrong_type(src, ts, rnd):
    xs = [t for t in ts if t[0] == "num" or t[0] == "str" and t[1][0] in "\"'" and not t[1].startswith('"""')]
    k, t, at = rnd.choice(xs)
    return put(src, at, len(t), f'"{t}"' if k == "num" else "0")


def lost_line(src, ts, rnd):
    lines = src.split("\n")
    ok = [i for i, x in enumerate(lines) if x.strip() and not x.rstrip().endswith((":", "(", "[", "{", ",")) and
          not x.strip().startswith(("#", "import", "from", "elif", "else", ")", "]", "}"))]
    i = rnd.choice(ok)
    indent = re.match(r"\s*", lines[i]).group(0)
    lines[i] = indent + "pass"
    return "\n".join(lines)


def lost_conversion(src, ts, rnd):
    ms = list(re.finditer(r"\b(int|float|str|len|sorted|abs|list|round)\(([^()]*)\)", src))
    if not ms:
        return None
    m = rnd.choice(ms)
    return src[:m.start()] + m.group(2) + src[m.end():]


def off_by_one(src, ts, rnd):
    xs = [t for t in ts if t[0] == "num" and "." not in t[1]] + [t for t in ts if t[1] in ("<", "<=", ">", ">=")]
    if not xs:
        return None
    k, t, at = rnd.choice(xs)
    flip = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
    return put(src, at, len(t), flip[t] if t in flip else str(int(t) + rnd.choice([1, -1])))


def wrong_op(src, ts, rnd):
    swap = {"+": "-", "-": "+", "*": "+", "==": "!=", "!=": "==", "%": "*", "//": "*", "+=": "-=", "-=": "+="}
    xs = [t for t in ts if t[1] in swap]
    k, t, at = rnd.choice(xs)
    return put(src, at, len(t), swap[t])


def range_end(src, ts, rnd):
    ms = list(re.finditer(r"range\(([^()]*(?:\([^()]*\)[^()]*)*)\)", src))
    if not ms:
        return None
    m = rnd.choice(ms)
    return src[:m.end() - 1] + " + 1" + src[m.end() - 1:]


KINDS = {f.__name__: f for f in (typo, wrong_name, drop_arg, swap_args, wrong_type, lost_line, lost_conversion,
                                 off_by_one, wrong_op, range_end)}


def static_py(src, path):
    r = subprocess.run([sys.executable, "-m", "pyflakes", path], capture_output=True, text=True)
    return r.stdout.strip() + r.stderr.strip()


def static_ale(src, path):
    r = subprocess.run([sys.executable, "-m", "aleron", "check", path], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"})
    return "" if r.returncode == 0 and "warning" not in r.stdout else r.stdout + r.stderr


def run(lang, path):
    cmd = [sys.executable, path] if lang == "py" else [sys.executable, "-m", "aleron", "run", path]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", "ALERON_CACHE": str(Path(path).parent / "cache"),
           "ALERON_ENGINE": "py"}        # one process: a hang can be killed
    try:
        p = subprocess.run(cmd, cwd=HERE / "data", capture_output=True, text=True, encoding="utf-8", timeout=10, env=env)
    except subprocess.TimeoutExpired:
        return "hang", ""
    return ("crash" if p.returncode else "ran"), p.stdout


def judge(job):
    lang, name, kind, src, want, tmp, k = job
    path = str(Path(tmp) / f"{name}_{kind}_{k}.{'ale' if lang == 'ale' else 'py'}")
    Path(path).write_text(src, encoding="utf-8")
    found = (static_ale if lang == "ale" else static_py)(src, path)
    how, out = run(lang, path)
    if lang == "ale" and found and how == "crash":     # refused by the check: would it be a bug? it does not run
        return lang, name, kind, "static", src, found
    if how == "ran" and out == want:
        return lang, name, kind, "static, harmless" if found else "harmless", src, found
    if found:
        return lang, name, kind, "static", src, found
    return lang, name, kind, {"ran": "wrong"}.get(how, how), src, out[-200:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", help="print the mutants of this outcome, e.g. ale:wrong")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    jobs = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for f in sorted((HERE / "aleron").glob("*.ale")):
            if a.names and f.stem not in a.names:
                continue
            py = HERE / "py" / (f.stem + ".py")
            for lang, p in (("py", py), ("ale", f)):
                src = p.read_text(encoding="utf-8")
                want = run(lang, str(p))[1]
                ts = toks(src)
                for kind, fn in KINDS.items():
                    rnd = random.Random(f"{f.stem}{kind}{a.seed}")
                    seen = {src}
                    for k in range(a.n):
                        for _ in range(20):
                            try:
                                new = fn(src, ts, rnd)
                            except IndexError:
                                new = None
                            if new and new not in seen:
                                seen.add(new)
                                jobs.append((lang, f.stem, kind, new, want, tmp, k))
                                break
        with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2)) as ex:
            res = list(ex.map(judge, jobs))
    base = {}
    for (lang, name, kind, _, want, _, _), r in zip(jobs, res):
        pass
    table = collections.defaultdict(collections.Counter)
    for lang, name, kind, how, src, detail in res:
        table[lang, kind][how] += 1
        table[lang, "ALL"][how] += 1
        if a.show and f"{lang}:{how}" in a.show.split(","):
            orig = (HERE / ("aleron" if lang == "ale" else "py") / f"{name}.{lang}").read_text(encoding="utf-8").split("\n")
            for x, y in zip(orig, src.split("\n")):
                if x != y:
                    print(f"{name} {kind}\n  - {x.strip()}\n  + {y.strip()}\n    {detail.strip()[:160]!r}")
                    break
    print(f"{'':18}{'Python + pyflakes':38}Aleron")
    for kind in [*KINDS, "ALL"]:
        row = f"{kind:18}"
        for lang in ("py", "ale"):
            c = table[lang, kind]
            bugs = sum(c[x] for x in ("static", "crash", "wrong", "hang"))
            row += f"{c['static']:4}/{bugs:<4} static {c['static'] / max(bugs, 1):4.0%}  wrong {c['wrong']:3}   "
        print(row)
    for lang in ("py", "ale"):
        print(lang, dict(table[lang, "ALL"]))


main()
