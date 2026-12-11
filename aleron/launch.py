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
    return os.path.join(base or os.path.join(os.path.expanduser("~"), ".cache"), "aleron")


def fingerprint() -> tuple:
    """Changes when any file of the compiler does."""
    newest, total, n = 0, 0, 0
    for e in os.scandir(HERE):
        if e.name.endswith((".py", ".js")):
            st = e.stat()
            newest, total, n = max(newest, st.st_mtime_ns), total + st.st_size, n + 1
    return (sys.hexversion, newest, total, n)


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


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
    return os.path.join(cache_dir(), f"{os.path.splitext(os.path.basename(full))[0]}-{zlib.crc32(full.encode()):08x}")


def store(file: str, c: dict) -> None:
    base = slot(file)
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
    return c, None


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
    c["code"] = marshal.dumps(compile(src if sources else tree, os.path.abspath(file), "exec", dont_inherit=True))
    return c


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
    from .guard import allowed_hosts
    allowed = allowed_hosts()
    hosts = sorted(e[4:] for e in effects if e.startswith("net:") and e[4:].lower() not in allowed)
    if not hosts:
        return None
    also = ", and reads files whose contents it could send there" if "fs" in effects else ""
    flags = " ".join(f"--allow-net {h}" for h in hosts)
    return (f"{file}:1:1 E0703 the program connects to {', '.join(hosts)}{also}\n"
            f"  fix:      only the person running it can allow that: aleron run {flags} {file}")


def run(file: str) -> int:
    if file.endswith(".py"):
        return run_python(file)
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
        store(file, c)
    no = refused(file, c["effects"])
    if no:
        print(no)
        return 1
    node = on_js(c, c["heavy"])
    if node:
        return run_js(node, c)
    return run_py(file, c)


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
    want = os.environ.get("ALERON_ENGINE", "auto")
    if c["has_js"] and "fs" in c["effects"] and os.environ.get("ALERON_ALLOW_DIR"):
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
        c["js"], c["later"] = translate(read(file), c, file.endswith(".py")), False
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
    if (c["has_js"] or c.get("later")) and (took is None or took < 0):
        try:                                 # opened now: a program that is fenced in cannot open it
            log = os.open(mark, os.O_WRONLY | os.O_CREAT)
        except OSError:
            pass
    start = time.perf_counter()
    try:
        return run_fenced(file, c["code"])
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
    except (SyntaxError, ValueError):
        return run_fenced(file)              # Python says what is wrong
    if not uses_torch(tree):
        found = plain.check(src, file, imports_all=True)
        if any(d.severity == "error" for d in found):
            from .cli import _report
            from .compiler import Result
            _report(Result(None, None, found, found[0]), file, False)
            return 1
        c = compile_python(file, fp)
        store(file, c)
        return run_plain(file, c)
    return run_torch(file)


def run_torch(file: str) -> int:
    """A Python program with PyTorch: checked as `aleron from-python` does."""
    import contextlib
    import gc
    import io
    import tempfile
    from types import SimpleNamespace
    from . import cli, guard
    gc.enable()
    allow = sorted(guard.allowed_hosts() - guard.LOOPBACK)
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
        name = os.path.splitext(os.path.basename(file))[0] + ".ale"
        bad = cli.cmd_from_python(SimpleNamespace(file=file, json=False, allow_net=allow, output=os.path.join(tmp, name)))
    if bad and " X0001 " not in out.getvalue():
        print(out.getvalue(), end="")
        return 1
    return run_fenced(file)


def run_fenced(file: str, code: bytes | None = None) -> int:
    """Run a file as Python, fenced in. code: what it was compiled to."""
    import gc
    from . import guard
    gc.enable()
    file = os.path.abspath(file)
    guard.keep_env()
    sys.argv, sys.path[0] = [file], os.path.dirname(file)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    guard.install([file])
    try:
        main = type(sys)("__main__")
        main.__file__, main.__builtins__ = file, __builtins__
        sys.modules["__main__"] = main
        exec(marshal.loads(code) if code else compile(read(file), file, "exec", dont_inherit=True), main.__dict__)
    except guard.Denied as ex:
        sys.stdout.flush()
        print(f"{file}: {ex}", file=sys.stderr)
        return 1
    except Exception as ex:                  # as Python shows it, without the lines of Aleron itself
        sys.stdout.flush()
        ex.__traceback__ = ex.__traceback__.tb_next
        sys.excepthook(type(ex), ex, ex.__traceback__)
        return 1
    return 0


def run_js(node: str, c: dict) -> int:
    cwd = os.path.realpath(".")
    args = [node, "--permission", f"--allow-fs-read={c['js_file']}"]
    args += [f"--allow-fs-read={os.path.abspath(p)}" for p in c["files"]]
    if "fs" in c["effects"]:
        args.append(f"--allow-fs-read={os.path.join(cwd, '*')}")
        if c["writes"]:
            args.append(f"--allow-fs-write={os.path.join(cwd, '*')}")
    args += ["--max-inlined-bytecode-size-cumulative=4000", "--stack-size=900", c["js_file"]]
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


def run_py(file: str, c: dict) -> int:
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
    if c["extern"]:                          # Python code runs: fence it in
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
        if c["has_js"] and not c["heavy"] and time.perf_counter() - start > SLOW and os.path.isfile(c["js_file"]):
            c["heavy"] = True
            c.pop("js", None)
            store(file, c)
    return 0
