"""`aleron run`: compile once, then start fast.

Nothing here imports the compiler unless the program (or Aleron) changed since the last run: the compiled program
is kept in the user's cache folder, with the source it came from. A program runs on one of two engines:

    py   the Python code generator's program, in this process
    js   the JavaScript code generator's program, on Node.js: much faster loops, but ~50 ms to start

A Python program that Aleron's own generators do not know (plain.py checked it) runs as Python, fenced in by
guard.py; if it is likely to run long, or did the last time, it runs as the JavaScript that pyjs.py makes of it.
That program gives up where JavaScript would not do what Python does: then Python runs it from the start.

Programs with tensors, models, the network or Python functions always use py. ALERON_ENGINE=py|js chooses.
Node.js runs the program with its permission model on: it can read and write the working folder only if the
program's effects say so ({fs}), it cannot use the network or start processes, and it gets no environment variables.
"""
from __future__ import annotations

import marshal
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
DEOPT = 0x40000000  # the exit code of a translated Python program that gave up, plus the bytes it had printed
GAVE_UP, ONE, QUICK = 97, 98, 96            # the same where exit codes are small; the program's own exit code 1; done in no time
SLOW = 0.4          # a py run this long (seconds) is started on js the next time


def cache_dir() -> str:
    base = os.environ.get("ALERON_CACHE")
    if base:
        return base
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    base = base or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "aleron") if os.path.isabs(base) else os.path.join(HERE, "__cache__")      # (never the folder of a program)


def kept_dir(folder: str) -> str:
    """Where the copies of the files are that programs in this folder have written over."""
    import zlib
    return os.path.join(cache_dir(), "kept", f"{os.path.basename(folder)}-{zlib.crc32(os.path.normcase(folder).encode()):08x}")


def fingerprint() -> tuple:
    """Changes when any file of the compiler does."""
    newest, total, n = 0, 0, 0
    for e in os.scandir(HERE):
        if e.name.endswith((".py", ".js")):
            st = e.stat()
            newest, total, n = max(newest, st.st_mtime_ns), total + st.st_size, n + 1
    return (sys.hexversion, newest, total, n)


TEXTS: dict = {}     # a program that is in no file (`aleron -c CODE`), under the name that it gets


def read(path: str) -> str:
    if path in TEXTS:
        return TEXTS[path]
    with open(path, encoding="utf-8") as f:
        return f.read().removeprefix("\ufeff")                  # (a mark that Windows PowerShell begins files with)


def runtime() -> str:
    """rt.js, with sum() as this version of Python has it."""
    text = read(os.path.join(HERE, "rt.js"))
    return text if sys.version_info >= (3, 12) else text.replace("let compensated = true;", "let compensated = false;")


def find_node() -> str | None:
    exe = "node.exe" if os.name == "nt" else "node"
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d and os.path.isabs(d):           # never a `node` of the working folder
            p = os.path.join(d, exe)
            if os.path.isfile(p):
                return p
    return None


def load(file: str, fp: tuple):
    """The compiled program, if it was compiled from just these sources."""
    try:
        with open(slot(file) + ".bin", "rb") as f:
            c = marshal.load(f)
        if c["fp"] == fp and all(read(p) == text for p, text in c["sources"].items()):
            return c
    except (OSError, ValueError, EOFError, TypeError, KeyError, UnicodeDecodeError):
        pass
    return None


def slot(file: str) -> str:
    full = os.path.abspath(file)
    if file in TEXTS:
        full += TEXTS[file]
        return os.path.join(cache_dir(), f"-c-{len(full)}-{zlib.crc32(full.encode('utf-8', 'replace')):08x}-{zlib.adler32(full.encode('utf-8', 'replace')):08x}")
    return os.path.join(cache_dir(), f"{os.path.splitext(os.path.basename(full))[0]}-{zlib.crc32(full.encode()):08x}")


def store(file: str, c: dict) -> None:
    base = slot(file)
    if file in TEXTS and c.get("js") is None:
        return
    try:
        os.makedirs(os.path.dirname(base), exist_ok=True)
        if c.get("js") is not None:
            write(base + ".js", c["js"].encode())
        write(base + ".bin", marshal.dumps({k: v for k, v in c.items() if k != "js"}))
        c["js_file"] = base + ".js"
    except OSError:
        pass                                 # no cache: every run compiles


def write(path: str, data: bytes) -> None:
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def keep(file: str, r) -> None:
    """After `aleron check`: the program is compiled for the run that follows."""
    try:
        fp = fingerprint()
        if file.endswith(".py"):
            from . import trees
            if r.ok and not uses_torch(trees.parse(read(file))):
                store(file, compile_python(file, fp))
            return
        c, _ = compile_file(file, fp, r)
        if c is not None:
            store(file, c)
        elif r.ok and r.beyond is not None:
            store(file, compile_plain(file, fp))
    except Exception:                        # the check is done; a run reports what is wrong
        if os.environ.get("ALERON_STRICT"):
            raise


def compile_file(file: str, fp: tuple, r=None):
    """(the compiled program, None) or (None, what the check found)."""
    from . import diagnostics, engine, jsgen
    from .compiler import analyze, as_python
    from .codegen import generate
    if r is None:
        r = analyze(read(file), file)
    if not r.ok or r.checker is None or "main" not in r.checker.fns:
        return None, r
    tensors = engine.uses_tensors(r.prog, r.checker)
    if r.python and not tensors:
        r.beyond = diagnostics.Diag("E0001", "", 1, 1)
        return None, r
    files = list(diagnostics.FILES)
    files[0] = file
    c = {"fp": fp, "sources": {os.path.abspath(p): read(p) for p in files}, "files": files,
         "tensors": tensors, "js": None, "js_file": slot(file) + ".js"}
    if not c["tensors"]:
        try:
            c["js"] = jsgen.generate(r.prog, r.checker, files)
        except jsgen.NoJs:
            pass
        except Exception:                    # a fault of the generator: the other one runs the program
            if os.environ.get("ALERON_STRICT"):
                raise
    c["heavy"] = engine.work(r.prog, r.checker) > engine.HEAVY
    c["has_js"] = c["js"] is not None
    c["effects"] = sorted(r.checker.fns["main"].effects)
    c["extern"] = sorted(p for p, tree in r.checker.pyfiles.items() if tree is not None)
    c["writes"] = engine.calls(r.prog, "write_file")
    try:
        c["py"] = generate(r.prog, r.checker)
    except Exception:                        # a fault of the generator: a Python program runs as Python
        if os.environ.get("ALERON_STRICT") or len(files) > 1 or (r := as_python(read(file), file)) is None:
            raise
        return None, r
    c["code"] = marshal.dumps(compile(c["py"], file + ".py", "exec"))
    if c["tensors"] and os.environ.get("ALERON_BACKEND", "auto") == "auto":
        from . import plan
        c["plan"] = plan.choose(r.prog, r.checker)
    return c, r


def uses_torch(tree) -> bool:
    from . import plain
    return any(m.split(".")[0] == "torch" for m in plain.imports(tree))


def compile_python(file: str, fp: tuple) -> dict:
    """A .py file, with the files it imports."""
    from . import pysafe
    return compile_plain(file, fp, dict(pysafe.sources([file])))


def compile_plain(file: str, fp: tuple, sources: dict | None = None) -> dict:
    """A Python program that Aleron checks and Python runs. sources: of a .py file, with the files it imports."""
    from . import trees
    from . import given, pywork
    src = read(file)
    c = {"fp": fp, "sources": sources or {os.path.abspath(file): src}, "plain": True, "files": [], "js_file": slot(file) + ".js"}
    tree = trees.parse(src) if sources else given.program(src)
    c["heavy"] = pywork.heavy(tree)
    c["later"] = not c["heavy"] and find_node() is not None
    if not c["later"]:                       # (else: once a run has taken long)
        c["js"] = translate(src, c, bool(sources))
    c["has_js"] = c.get("js") is not None
    if not sources:
        from . import pysafe
        c["sources"].update(pysafe.sources([file]))
    c["libraries"], c["net"] = libraries(c["sources"], tree)
    c["code"] = marshal.dumps(compile(src if sources else tree, os.path.abspath(file), "exec", dont_inherit=True))
    return c


def libraries(sources: dict, tree) -> tuple:
    """(big libraries that a program imports, whether something that it imports uses the network)"""
    from . import plain, pysafe, trees
    names = set().union(*(plain.imports(t) for t in [tree, *(trees.parse(s) for p, s in sources.items() if p.endswith(".py"))]))
    tops = {n.split(".")[0] for n in names}
    own = {os.path.splitext(os.path.basename(p))[0] for p in sources} | {os.path.basename(os.path.dirname(p)) for p in sources}
    net = bool(tops - own - sys.stdlib_module_names | tops & pysafe._NET_MODULES | tops & {
        "asyncio", "socketserver", "multiprocessing", "concurrent", "logging", "wsgiref", "webbrowser", "select", "selectors"})
    procs = ["multiprocessing"] if tops & {"multiprocessing", "concurrent"} and any(
        "multiprocessing" in s or "ProcessPoolExecutor" in s for s in sources.values()) else []
    return [*(n for n in ("numpy", "torch") if n in tops - own), *procs], net


def translate(src: str, c: dict, python: bool = False) -> str | None:
    """A Python program as JavaScript, or None. Sets c's `pyjs`, `heavy`, `effects` and `writes`."""
    import ast
    from . import given, pyjs, pywork
    try:
        tree = ast.parse(src) if python else given.program(src)
    except (SyntaxError, ValueError):
        return None
    c["heavy"] = c.get("heavy") or pywork.heavy(tree)
    try:
        js, reads = pyjs.generate(tree)
    except pyjs.NoJs:
        return None
    except Exception:                        # a fault of the translator: Python runs the program
        if os.environ.get("ALERON_STRICT"):
            raise
        return None
    c.update(pyjs=True, effects=["fs"] if reads else [], writes=False)
    flags = f"const CANSEND = {'true' if os.name == 'nt' else 'false'}, WHY = {'true' if os.environ.get('ALERON_WHY') else 'false'};"
    return "\n".join([runtime(), flags, read(os.path.join(HERE, "pyrt.js")), js])


def refused(file: str, effects) -> str | None:
    """The hosts a program names are its author's wish; whether it may connect is for the person who runs it."""
    from .guard import may_reach
    hosts = sorted(e[4:] for e in effects if e.startswith("net:") and not may_reach(e[4:].lower()))
    if not hosts:
        return None
    also = ", and reads files whose contents it could send there" if "fs" in effects else ""
    return (f"{os.path.basename(file)} E0703 the program connects to {', '.join(hosts)}{also}; "
            f"fix: do without it, or tell the person running it, who alone may allow that")


ARGS: list = []                             # what the program is called with
PACKAGE = [None, None]                      # of `aleron run -m package.module`: the folder of the package, its name


def run_named(name: str, args) -> int:
    """`aleron run -m package.module`: one of the working folder, or the tests."""
    at = os.path.join(os.getcwd(), *name.split("."))
    file = os.path.join(at, "__main__.py") if os.path.isdir(at) else at + ".py"
    if os.path.isfile(file):
        PACKAGE[:] = [os.getcwd(), name if os.path.isdir(at) else name.rpartition(".")[0]]
        return run(file, args)
    if name in ("pytest", "unittest"):
        return run_tests(name, list(args))
    if name in ("json.tool", "base64", "gzip", "tarfile", "zipfile", "calendar"):              # tools of Python's own
        return run_text(f"from {name} import main\nmain({'sys.argv[1:]' if name == 'calendar' else ''})", args)
    if name in ("pip", "ensurepip", "venv", "uv", "conda"):
        say(f"E0702 `{name}` installs what nobody has checked; fix: do without, or ask the person to install it")
        return 1
    say(f"E0101 there is no module `{name}` in this folder")
    return 1


def files_in(at: str, wanted=lambda name: name.endswith((".py", ".ale"))) -> list:
    """The programs in a folder."""
    out = []
    for folder, dirs, names in os.walk(at):
        dirs[:] = sorted(d for d in dirs if d[:1] != "." and d not in ("__pycache__", "node_modules", "venv", "site-packages"))
        out += [os.path.normpath(os.path.join(folder, n)) for n in sorted(names) if wanted(n)]
    return out


def run_tests(name: str, args: list) -> int:
    """pytest or unittest: the files of tests are checked first, then run fenced in."""
    from . import cli, guard, local, pysafe
    from .diagnostics import shown

    def test(n: str) -> bool:
        return n.endswith(".py") and n.startswith("test") or n.endswith("_test.py") or n == "conftest.py"
    paths = [p for a in args if os.path.exists(p := a.split("::")[0])] or ["."]
    files = [f for p in paths for f in ([p] if os.path.isfile(p) else files_in(p, test))]
    bad = False
    for f in files:
        try:
            r = cli.check_python(f)
        except SyntaxError as ex:
            say(misspelt(f, ex))
            bad = True
            continue
        if not r.ok:
            say(shown([d for d in r.diags if d.severity == "error"], f))
            bad = True
    if bad:
        return 1
    sources = dict(pysafe.sources(files))
    show_hidden(guard.keep_env(), sources)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        tests = __import__(name)
        for lib in ("numpy", "torch"):
            if any(f"import {lib}" in s or f"from {lib}" in s for s in sources.values()):
                __import__(lib)
    except ImportError as ex:
        say(f"E0101 there is no module `{ex.name}`")
        return 1
    sys.path.insert(0, os.getcwd())
    sys.argv = [name, *args]
    local.install(sources, os.getcwd())
    guard.install()
    if name == "pytest":                     # (its cache would be a hidden folder)
        quiet = ["-q", "--no-header", "--tb=short", *([] if any(a in ("--lf", "--ff", "--nf") for a in args) else ["-p", "no:cacheprovider"])]
        return int(tests.main([*quiet, *args]))
    tests.main(module=None, argv=["unittest", *args])
    return 0


def show_hidden(gone: set, sources: dict) -> None:
    """The variables of the environment that a program asks for and cannot see."""
    for src in sources.values():
        if "environ" in src or "getenv" in src:
            import re
            for name in dict.fromkeys(re.findall(r"""(?:environ(?:\.get\(|\[)|getenv\()\s*["'](\w+)""", src)):
                if name.upper() in gone:
                    print(f"note: {name} is set, which the program cannot see (aleron run --allow-env {name})", file=sys.stderr)


def run(file: str, args=()) -> int:
    return ended(run_one, file, args)


def ended(f, *args) -> int:
    """f(*args), and what the process is to say when it ends, if there is a fence in it."""
    status = 1
    try:
        status = f(*args)
    except SystemExit as ex:
        status = ex.code if type(ex.code) is int else 0 if ex.code is None else int.__add__(ex.code, 0) if issubclass(type(ex.code), int) else 1
        raise
    except KeyboardInterrupt:
        status = 130
        raise
    finally:
        if "aleron.guard" in sys.modules:
            sys.modules["aleron.guard"].leave(status)
    return status


def run_module(name: str, args) -> int:
    return ended(run_named, name, args)


def run_one(file: str, args=()) -> int:
    ARGS[:] = args
    sys.setrecursionlimit(20000)             # for the check
    try:
        return run_python(file) if file.endswith(".py") else run_ale(file)
    except SyntaxError as ex:                # one that only Python's compiler finds (`yield` outside a function)
        say(misspelt(file, ex))
        return 1
    except RecursionError:
        say(f"{os.path.basename(file)} E0001 nested too deeply")
        return 1


def run_text(text: str, args=()) -> int:
    """`aleron -c CODE`, `aleron -` (what comes in): a Python program that is in no file. It imports what it uses by itself."""
    file = os.path.join(os.getcwd(), "-c.py")
    TEXTS[file] = text.removeprefix("\ufeff").replace("\r\n", "\n")
    return run(file, args)


def misspelt(file: str, ex: SyntaxError) -> str:
    at = os.path.basename(ex.filename if ex.filename and ex.filename[:1] != "<" else file)
    return f"{at}:{ex.lineno or 1} E0001 {ex.msg}"


def run_ale(file: str) -> int:
    fp = fingerprint()
    c = load(file, fp)
    if c is not None and c.get("plain"):
        return run_plain(file, c)
    if c is None:
        import gc
        gc.disable()                         # (for a check that is over in no time)
    if c is None or c.get("plan") or c.get("extern"):           # a tensor program: the choice of numpy or torch depends on its data
        try:
            if c is None and is_python(file):
                from . import pylike
                warn(pylike.FOUND, file)
                c = compile_plain(file, fp)
                store(file, c)
                return run_plain(file, c)
            c, r = compile_file(file, fp)
        except OSError as ex:
            print(f"cannot read {file}: {ex.strerror or ex}", file=sys.stderr)
            return 1
        if c is None and r.ok and r.beyond is not None:
            c = compile_plain(file, fp)
            store(file, c)
            return run_plain(file, c)
        if c is None:
            from .cli import _report
            _report(r, file, False)
            if r.ok:
                print(f"{file}:1:1 E0101 no `fn main()` to run")
            return 1
        warn(r.diags, file)
        store(file, c)
    no = refused(file, c["effects"])
    if no:
        print(no)
        return 1
    slow, sign = slot(file) + ".slow", str(zlib.crc32(read(file).encode()))
    heavy = c["heavy"]
    if c["has_js"] and not heavy:
        try:
            heavy = read(slow) == sign
        except (OSError, ValueError):
            pass
    node = on_js(c, heavy)
    if node:
        return run_js(node, c)
    return run_py(file, c, slow, sign)


def is_python(file: str) -> bool:
    from . import diagnostics, pylike
    diagnostics.FILES[:] = [os.path.normpath(file)]
    try:
        return pylike.checked(read(file), file)
    except OSError:
        raise
    except Exception:                        # a fault of the checker
        if os.environ.get("ALERON_STRICT"):
            raise
        return False


def on_js(c: dict, heavy: bool) -> str | None:
    """Node.js, if it is to run this program."""
    from .guard import allowed_dirs
    want = os.environ.get("ALERON_ENGINE", "auto")
    if c["has_js"] and "fs" in c["effects"] and allowed_dirs():
        return None                          # the permission model of Node.js knows the working folder only
    if c["has_js"] and (want == "js" or want == "auto" and heavy) and os.path.isfile(c["js_file"]):
        return find_node()
    return None


def run_plain(file: str, c: dict) -> int:
    """Run a Python program that plain.py has checked."""
    mark, sign = slot(file) + ".slow", str(zlib.crc32(read(file).encode()))
    try:                                     # how long it took on py (seconds), 0: shorter than on js, -1: probably
        with open(mark) as f:
            had, took = f.read().split()
            took = float(took) if had == sign else None
    except (OSError, ValueError):
        took = None
    if c.get("later") and (took and took > 0 or os.environ.get("ALERON_ENGINE") == "js"):
        c["js"], c["later"] = translate(read(file), c, file.endswith(".py") and file not in TEXTS), False
        c["has_js"] = c["js"] is not None
        store(file, c)
    node = on_js(c, c["heavy"] if took is None else took > 0)
    if node:
        start = time.perf_counter()
        code = run_translated(node, file, c)
        if code is not None:
            if took and 0 < took < time.perf_counter() - start or took is None and code == QUICK:
                try:
                    with open(mark, "w") as f:
                        f.write(sign + (" 0" if took else " -1"))
                except OSError:
                    pass
            return 0 if code == QUICK else code
    log = None
    if (c["has_js"] or c.get("later")) and file not in TEXTS and (took is None or took < 0):
        try:                                 # opened now: a program that is fenced in cannot open it
            log = os.open(mark, os.O_WRONLY | os.O_CREAT)
        except OSError:
            pass
    start = time.perf_counter()
    try:
        return run_fenced(file, c["code"], c["sources"], c["libraries"], c["net"])
    finally:
        took = time.perf_counter() - start
        if log is not None and took > SLOW:
            try:
                os.ftruncate(log, 0)
                os.write(log, f"{sign} {took:.3f}".encode())
            except OSError:                  # the program closed it
                pass


def run_translated(node: str, file: str, c: dict) -> int | None:
    """Run the JavaScript of a Python program. None if it gave up: what it printed is not printed a second time."""
    code = run_js(node, c)
    if 0 <= code < 256 and code not in (1, GAVE_UP, ONE, 134):
        return code
    if code == ONE:
        return 1
    if code in (-2, 130, -0x3FFFFEC6, 0xC000013A):              # the person stopped it
        return 130
    c["has_js"] = False
    c.pop("js", None)
    store(file, c)
    if DEOPT <= code < 2 * DEOPT:
        sys.stdout = skipping(code - DEOPT)
    return None


def skipping(left: int):
    """Standard output, without the first bytes."""
    import io

    class Rest(io.RawIOBase):
        def writable(self):
            return True

        def isatty(self):
            return to.isatty()

        def fileno(self):
            return to.fileno()

        def write(self, b):
            nonlocal left
            n = len(b)
            if left < n:
                to.write(memoryview(b)[left:])
                to.flush()
            left = max(0, left - n)
            return n

    to = sys.stdout.buffer
    return io.TextIOWrapper(io.BufferedWriter(Rest()), encoding="utf-8", line_buffering=to.isatty())


def warn(found, file: str) -> None:
    """What looks wrong in a program that runs all the same (the first time): `aleron run` is all that an agent may do."""
    found = [d for d in found if d.severity == "warning"]
    if found:
        from .diagnostics import shown
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
        print(shown(found, file), file=sys.stderr, flush=True)


def say(text: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


def check(*files: str) -> int:
    """`aleron check`, without the compiler where Python is all there is."""
    import gc
    gc.disable()
    every = [f for p in files for f in (files_in(p) if os.path.isdir(p) else [p])]
    if len(every) == 1:
        return check_file(every[0])
    import contextlib
    import io
    bad = 0
    for f in every:                          # (what there is to say about them)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            bad |= check_file(f)
        lines = [f"{os.path.basename(f)}: {x}" if x.startswith("note:") else x
                 for x in out.getvalue().rstrip().splitlines() if x.strip() != "ok"]
        if lines:
            say("\n".join(lines))
    if not bad:
        say("ok")
    return bad


def check_file(file: str) -> int:
    sys.setrecursionlimit(20000)
    try:
        return look_at(file)
    except OSError as ex:
        print(f"cannot read {file}: {ex.strerror or ex}", file=sys.stderr)
    except UnicodeDecodeError as ex:
        say(f"{os.path.basename(file)} E0001 {ex}; fix: save it as UTF-8")
    except RecursionError:
        say(f"{os.path.basename(file)} E0001 nested too deeply")
    return 1


def look_at(file: str) -> int:
    if file.endswith(".py") and study(file) is None:
        from . import plain, trees
        try:
            src = read(file)
            tree = trees.parse(src)
        except SyntaxError as ex:
            say(misspelt(file, ex))
            return 1
        except (OSError, ValueError, RecursionError):
            tree = None
        if tree is not None and not uses_torch(tree) and not any(w in src for w in ("nn.", "cross_entropy", "torch", ".std(")):
            from .diagnostics import WAIVED, told_waived
            WAIVED.clear()
            found = plain.check(src, file, imports_all=True)
            if found is not None:
                from .diagnostics import shown
                bad = any(d.severity == "error" for d in found)
                if not bad:
                    try:
                        store(file, compile_python(file, fingerprint()))
                    except SyntaxError as ex:
                        say(misspelt(file, ex))
                        return 1
                    except Exception:        # a run reports what is wrong
                        if os.environ.get("ALERON_STRICT"):
                            raise
                say(shown(found, file) or "ok")
                if WAIVED:
                    say(told_waived())
                return int(bad)
    from types import SimpleNamespace
    from .cli import cmd_check
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return cmd_check(SimpleNamespace(file=file, json=False, types=False))


def study(path: str) -> str | None:
    """The `.aleron-checklog` file in the folders above, which keeps a record of every check (see cli.py)."""
    d = os.path.dirname(os.path.abspath(path))
    while True:
        marker = os.path.join(d, ".aleron-checklog")
        if os.path.isfile(marker):
            return marker
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


def run_python(file: str) -> int:
    """`aleron run x.py`: check it, then run it fenced in (guard.py), or as JavaScript."""
    fp = fingerprint()
    c = load(file, fp)
    if c is not None and c.get("plain"):
        return run_plain(file, c)
    import gc
    from . import plain, trees
    gc.disable()                             # (for a check that is over in no time)
    try:
        src = read(file)
        tree = trees.parse(src)
    except OSError as ex:
        print(f"cannot read {file}: {ex.strerror or ex}", file=sys.stderr)
        return 1
    except ValueError as ex:                 # (a null character)
        say(f"{os.path.basename(file)} E0001 {ex}" + ("; fix: save it as UTF-8" if isinstance(ex, UnicodeDecodeError) else ""))
        return 1
    if not uses_torch(tree):
        found = plain.check(src, file, imports_all=file not in TEXTS)
        if any(d.severity == "error" for d in found):
            from .diagnostics import shown
            say(shown(found, file))
            return 1
        warn(found, file)
        c = compile_python(file, fp) if file not in TEXTS else compile_plain(file, fp)          # (which imports what it uses)
        store(file, c)
        return run_plain(file, c)
    return run_torch(file)


def run_torch(file: str) -> int:
    """A Python program with PyTorch: the shapes of its tensors are checked too."""
    import gc
    from . import cli
    from .diagnostics import shown
    gc.enable()
    r = cli.check_python(file)
    if not r.ok:
        say(shown(r.diags, file))
        return 1
    warn(r.diags, file)
    return run_fenced(file, libraries=["torch", "multiprocessing"] if "multiprocessing" in read(file) else ["torch"])


def run_fenced(file: str, code: bytes | None = None, sources=None, libraries=(), net: bool = True) -> int:
    """Run a file as Python, fenced in. code: what it was compiled to. sources: the files that were checked, with their text.
    libraries: what it imports that takes long to load (faster before there is a fence)."""
    import gc
    from . import guard, local
    gc.enable()
    sys.setrecursionlimit(1000)
    given, file = file, os.path.abspath(file)
    folder = PACKAGE[0] or os.path.dirname(file)
    show_hidden(guard.keep_env(), sources or {file: read(file)})
    sys.argv = ["-c" if file in TEXTS else given, *ARGS]
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for name in libraries:
        try:
            if name == "multiprocessing":
                from . import procs
                procs.install()
            else:
                __import__(name)
                if name == "torch":
                    from . import procs
                    procs.loaders()
        except ImportError:                  # the program says so itself
            pass
    sys.path.insert(0, folder)
    local.install(sources or {}, folder)
    guard.install([file], net)
    try:
        main = type(sys)("__main__")
        main.__file__, main.__builtins__, main.__package__ = file, __builtins__, PACKAGE[1]
        sys.modules["__main__"] = main
        code = marshal.loads(code) if code else compile(read(file), file, "exec", dont_inherit=True)
        if "threading" in code.co_names or "threading" in sys.modules:
            import threading

            def ends(args):
                if args.exc_value is None or (text := crash(args.exc_value, file)) is None:
                    return usual(args)
                print(text, file=sys.stderr)
            usual, threading.excepthook = threading.excepthook, guard.closed(ends)
        exec(code, main.__dict__)
    except guard.Denied as ex:
        flush()
        print(f"{os.path.basename(file)}: {ex}", file=sys.stderr)
        return 1
    except Exception as ex:
        flush()
        ex.__traceback__ = ex.__traceback__.tb_next     # without the lines of Aleron itself
        try:
            text = None if getattr(sys.excepthook, "__module__", "") == "__main__" else crash(ex, file)     # (the hook of the program)
        except Exception:
            text = None
        if text is None:
            sys.excepthook(type(ex), ex, ex.__traceback__)
        else:
            from .veil import veil
            print(veil(text.encode("utf-8", "replace")).decode(), file=sys.stderr)
        return 1
    return 0


def flush() -> None:
    try:
        sys.stdout.flush()
    except Exception:            # (the program has closed it, or put something else there)
        pass


def crash(ex, file: str) -> str | None:
    """An error that nothing caught, for the AI that fixes the program: the line, the values it used (of a text or a list its size only,
    since that may come from a file that nobody has read), and the lines that led there."""
    import itertools
    import re
    if isinstance(ex, BaseExceptionGroup):
        return None
    if isinstance(ex, SyntaxError):
        return misspelt(file, ex)
    folder = os.path.dirname(file)
    calls, last, tb = [], None, ex.__traceback__
    while tb is not None:
        at = tb.tb_frame.f_code.co_filename
        if os.path.dirname(os.path.abspath(at)) == folder:
            last = tb
            where = f"{'' if at == file else os.path.basename(at) + ':'}{tb.tb_lineno}"
            if not calls or calls[-1][0] != where:
                calls.append([where, 0])
            calls[-1][1] += 1
        tb = tb.tb_next
    if last is None:
        return None
    f, at = last.tb_frame, last.tb_frame.f_code.co_filename
    line = read(at).splitlines()[last.tb_lineno - 1]
    if len(line) > 100:                          # the part of it that failed is enough
        a, b, start, end = next(itertools.islice(f.f_code.co_positions(), last.tb_lasti // 2, None), (0, 1, 0, 0))
        if a == b == last.tb_lineno and end:
            line = "... " + line.encode()[start:end].decode("utf-8", "replace")
    line = line.strip()
    kind = type(ex).__module__
    text = f"{os.path.basename(at)}:{last.tb_lineno} {'' if kind in ('builtins', '__main__') else kind + '.'}{type(ex).__name__}"
    said = str(ex).strip()
    if said:
        text += f": {said}"
    text += f"\n  {line[:200]}"
    values = {}
    for m in re.finditer(r"(?<![\w.\"'])([A-Za-z_]\w*)((?:\.\w+)*)", line):
        name, rest = m[1], m[2]
        if name not in f.f_locals and name not in f.f_globals:
            continue
        v = f.f_locals[name] if name in f.f_locals else f.f_globals[name]
        for part in rest.split(".")[1:2]:
            if hasattr(type(v), "__dict__") and isinstance(d := getattr(v, "__dict__", None), dict) and part in d:
                v, name = d[part], f"{name}.{part}"
        if len(values) < 8 and name not in values and (t := sized(v)):
            values[name] = t
    if values:
        text += "  # " + " ".join(f"{k}={v}" for k, v in values.items())
    if len(calls) > 1:
        text += "\n  called at " + " > ".join(w + (f" ({n} times)" if n > 1 else "") for w, n in calls[:-1][-12:])
    if (c := ex.__cause__ or (None if ex.__suppress_context__ else ex.__context__)) is not None:
        text += f"\n  after {type(c).__name__}: {str(c)[:200]}"
    return text


def sized(v) -> str | None:
    if v is None or type(v) in (bool, int, float):
        return repr(v)[:30]
    t = type(v)
    if hasattr(v, "shape") and t.__module__.partition(".")[0] in ("numpy", "torch", "aleron"):
        return f"{t.__name__}{tuple(v.shape)} {str(v.dtype).rpartition('.')[2]}" if not isinstance(v, type) else None
    if t in (str, bytes, list, tuple, dict, set, frozenset):
        return f"{t.__name__}[{len(v)}]"
    return t.__name__ if t.__module__ == "__main__" else None


def run_js(node: str, c: dict) -> int:
    cwd = os.path.realpath(".")
    args = [node, "--permission", f"--allow-fs-read={c['js_file']}"]
    args += [f"--allow-fs-read={os.path.abspath(p)}" for p in c["files"]]
    if "fs" in c["effects"]:
        args.append(f"--allow-fs-read={os.path.join(cwd, '*')}")
        if c["writes"]:
            args.append(f"--allow-fs-write={os.path.join(cwd, '*')}")
    args += ["--max-inlined-bytecode-size-cumulative=4000", "--stack-size=900", c["js_file"]]
    if c["writes"] and "fs" in c["effects"]:
        kept = kept_dir(cwd)
        os.makedirs(kept, exist_ok=True)
        at = os.path.join(kept, "*")
        args[1:1] = [f"--allow-fs-read={at}", f"--allow-fs-write={at}"]
        args.append(kept)
    env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "LANG", "LC_ALL")}
    sys.stdout.flush()
    if os.name != "nt":
        if c.get("pyjs"):
            return os.spawnve(os.P_WAIT, node, args, env)
        os.execve(node, args, env)
    # os.spawnve crashes the process on Windows when the environment lacks variables that the C runtime expects:
    # make the environment of this process the small one (it has nothing left to do but wait)
    saved = dict(os.environ)
    try:
        for k in saved:
            if k not in env:
                del os.environ[k]
        job = end_together()  # noqa: F841 - its handle lives as long as this process
        return os.spawnv(os.P_WAIT, node, [quote(a) for a in args])
    finally:
        os.environ.update(saved)


def end_together():
    """Windows: whoever stops this process (a time limit, say) stops the Node.js it started too."""
    try:
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.CreateJobObjectW.restype = ctypes.c_void_p
        job = ctypes.c_void_p(k.CreateJobObjectW(None, None))
        info = ctypes.create_string_buffer(144)                  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        info[16:20] = (0x2000).to_bytes(4, "little")             # its LimitFlags: KILL_ON_JOB_CLOSE
        if k.SetInformationJobObject(job, 9, info, 144):
            k.AssignProcessToJobObject(job, ctypes.c_void_p(-1))
        return job
    except (ImportError, OSError, AttributeError):
        return None


def quote(a: str) -> str:
    """One argument for CreateProcess, which gets a single command line."""
    if a and not any(ch in a for ch in ' \t"'):
        return a
    out, slashes = '"', 0
    for ch in a:
        if ch == "\\":
            slashes += 1
            continue
        out += "\\" * (slashes * 2 + 1 if ch == '"' else slashes) + ch
        slashes = 0
    return out + "\\" * (slashes * 2) + '"'


def run_py(file: str, c: dict, slow: str, sign: str) -> int:
    import gc
    gc.enable()
    why = ""
    if not c["tensors"]:
        os.environ["ALERON_BACKEND"] = "none"
    elif c.get("plan") and "aleron.runtime" not in sys.modules:
        choice, est = c["plan"]
        os.environ["ALERON_BACKEND"] = choice
        why = f" (auto: est. {est['numpy_seconds']:.2g} s of numpy compute; ALERON_BACKEND=torch|numpy to override)"
    from . import runtime
    if c["tensors"]:
        if os.environ.get("ALERON_VERBOSE"):
            print(f"// backend: {runtime.BACKEND}{why}", file=sys.stderr)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.setrecursionlimit(20000)
    log = None
    if c["has_js"]:
        try:                                 # opened now: a program that is fenced in cannot open it
            log = os.open(slow, os.O_WRONLY | os.O_CREAT)
        except OSError:
            pass
    if c["extern"] or c["effects"] or c["tensors"]:             # the rest reaches nothing
        from . import guard
        guard.keep_env()
        guard.install([*c["files"], *c["extern"]])
    start = time.perf_counter()
    try:
        exec(marshal.loads(c["code"]), {"__name__": "__main__"})
    except Exception as ex:
        if os.environ.get("ALERON_TRACEBACK"):
            raise
        sys.stdout.flush()
        from .cli import _runtime_error
        _runtime_error(ex, file, file + ".py", c["py"])
        return 1
    finally:
        if log is not None and time.perf_counter() - start > SLOW:
            try:
                os.ftruncate(log, 0)
                os.write(log, sign.encode())
            except OSError:
                pass
    return 0
