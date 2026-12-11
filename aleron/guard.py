"""What a running program may reach: files, hosts, processes, environment variables.

Two layers. The builtins (read_file, write_file, read_csv, save_model, load_model, http_get) ask `check_path` /
`check_url` first and turn a refusal into an `err(...)` value; rt.js has the same rules. `install` adds an audit
hook for programs that run Python code (`extern`, `aleron run x.py`): it stops the actions below whoever asks.

  files      reads and writes stay in the working folder; files that hold secrets (.ssh, .env, *.pem, ...) are
             refused even there; a program never writes a hidden file (.git/hooks, .vscode), an executable, or over
             existing source code
  network    loopback, and the hosts the person running the program allows (--allow-net HOST)
  processes  none
  environment  only the variables programs need (`keep_env`): no tokens, no keys

The person running the program widens this with --allow-dir DIR / --allow-net HOST. The audit hook is a fence
against careless or injected code, not a sandbox: native code can step over it.
"""
from __future__ import annotations

import os
import sys

LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
DEVICES = {"con", "prn", "aux", "nul", *(f"{d}{k}" for d in ("com", "lpt") for k in range(10))}
SECRET_DIRS = {".ssh", ".aws", ".gnupg", ".kube", ".azure", ".docker", ".git"}
SECRET_NAMES = {".env", ".netrc", ".pgpass", ".npmrc", ".pypirc", ".git-credentials", "credentials", "credentials.json",
                *(f"id_{k}{e}" for k in ("rsa", "dsa", "ecdsa", "ed25519") for e in ("", ".pub")),
                *(f"secret{n}.{e}" for n in ("", "s") for e in ("json", "yml", "yaml", "toml"))}
SECRET_ENDS = (".pem", ".key", ".p12", ".pfx", ".kdbx")
EXECUTABLE = tuple("." + e for e in "exe dll com scr msi bat cmd ps1 psm1 vbs vbe wsf hta lnk url reg sh bash so dylib pyd "
                   "pth jar app".split())
SOURCE = (*("." + e for e in "py pyw js mjs cjs ts tsx jsx ale rs go c cc cpp h hpp java rb php toml cfg ini lock".split()),
          "package.json", "package-lock.json", "makefile", "dockerfile")


# no `re` here: importing it takes longer than a small program
def names_of(path: str) -> list:
    return path.lower().replace("\\", "/").split("/")


def secret(path: str) -> bool:
    names = names_of(path)
    last = names[-1]
    return (last in SECRET_NAMES or last.startswith(".env.") or last.endswith(SECRET_ENDS)
            or any(n in SECRET_DIRS for n in names))


def hidden(path: str) -> bool:
    return any(n.startswith(".") and n not in (".", "..") for n in names_of(path))


def executable(path: str) -> bool:
    return path.lower().endswith(EXECUTABLE)


def source(path: str) -> bool:
    return path.lower().endswith(SOURCE)


def allowed_dirs() -> list:
    return [d for d in os.environ.get("ALERON_ALLOW_DIR", "").split(os.pathsep) if d]


def allowed_hosts() -> set:
    return LOOPBACK | {h.strip().lower() for h in os.environ.get("ALERON_ALLOW_NET", "").split(",") if h.strip()}


def beneath(path: str, root: str) -> bool:
    path, root = os.path.normcase(path), os.path.normcase(root)
    return path == root or path.startswith(root if root.endswith(os.sep) else root + os.sep)


def plain_name(path: str) -> bool:
    """Not a device, an alternate data stream (`x::$DATA`) or a name Windows would change (`.env `)."""
    if "\0" in path:
        return False
    if os.name != "nt":
        return True
    rest = os.path.splitdrive(path)[1]
    return ":" not in rest and not any(
        n not in ("", ".", "..") and n[-1] in " ." or n.split(".")[0] in DEVICES for n in names_of(rest))


def check_path(path: str, write: bool = False) -> str | None:
    """Why the program may not use this file, or None."""
    outside = f'capability denied: "{path}" is outside the program\'s folder'
    if not plain_name(path):
        return f'capability denied: "{path}" is not a plain file name'
    roots = [os.path.abspath("."), *map(os.path.abspath, allowed_dirs())]
    full = os.path.abspath(path)
    if not any(beneath(full, r) for r in roots):           # by its name: a network path is never even looked up
        return outside
    real, real_roots = os.path.realpath(full), [os.path.realpath(r) for r in roots]
    root = next((r for r in real_roots if beneath(real, r)), None)
    if root is None:                                       # a link that leads out
        return outside
    rel = os.path.relpath(real, root)
    if secret(path) or secret(rel):
        return f'capability denied: "{path}" holds secrets'
    if write:
        if hidden(rel):
            return f'capability denied: "{path}" is a hidden file or folder'
        if executable(rel):
            return f'capability denied: "{path}" would be an executable file'
        if source(rel) and os.path.exists(real):
            return f'capability denied: "{path}" is source code'
    return None


def static_path(path: str, write: bool = False):
    """(code, why) for a path written in the program that a run would refuse, or None. Looks at no file."""
    if secret(path):
        return "E0704", f"`{path}` is a place where keys and credentials are kept"
    if not plain_name(path):
        return "E0705", f"`{path}` is not a plain file name"
    drive = path[0] in "\\/" or path[1:2] == ":"
    norm = os.path.normpath(path.replace("\\", "/")).replace("\\", "/")
    elsewhere = os.name != "nt" and path[1:2] == ":"        # C:/x: no folder here, and another one on Windows
    if elsewhere or (drive or norm == ".." or norm.startswith("../")) and check_path(path):
        return "E0705", f"`{path}` is outside the working folder"
    if write and (hidden(norm) or executable(norm)):
        return "E0705", f"`{path}` is a hidden or executable file, which a program may not write"
    return None


def check_url(url: str, declared) -> str | None:
    import re
    import urllib.parse
    try:
        u = urllib.parse.urlparse(url)
        host = u.hostname
    except ValueError:
        return f'capability denied: "{url}" is not a URL'
    if u.scheme.lower() not in ("http", "https") or re.search(r"[\\\s\x00-\x1f]", url.split("?")[0]):
        return f'capability denied: "{url}" is not an http(s) URL'
    if host not in declared:
        return f'capability denied: host "{host}" is not declared with net("...") in this fn\'s uses clause'
    return None


# ---------------------------------------------------------------- for programs that run Python code
KEEP = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME",
        "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "PROGRAMFILES", "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "OS", "LANG", "LC_ALL", "TZ", "TERM", "COLUMNS", "LINES",
        "VIRTUAL_ENV", "HOMEDRIVE", "HOMEPATH"}
KEEP_START = ("PYTHON", "OMP_", "MKL_", "OPENBLAS_", "CUDA_", "TORCH_", "KMP_", "ALERON_", "NUMEXPR_")


def keep_env() -> None:
    gone = set()
    for k in list(os.environ):
        u = k.upper()
        if u not in KEEP and not u.startswith(KEEP_START) or any(
                w in u for w in ("TOKEN", "SECRET", "PASSW", "API_KEY", "APIKEY", "CREDENTIAL")):
            del os.environ[k]
            gone.add(u)
    first = getattr(sys.modules.get(os.name), "environ", {})         # what `os` made its own copy from
    for k in list(first):
        if (k.decode(errors="replace") if isinstance(k, bytes) else k).upper() in gone:
            del first[k]


class Denied(PermissionError):
    pass


def install(files=()) -> None:
    """From here on, this process stays in the working folder, on the allowed hosts, and starts nothing.
    files: what it may read elsewhere besides Python's own folders."""
    sealed()["fence"](files)


def sealed() -> dict:
    """What is in this file, on copies of `os`, `os.path` and the built-in functions: a program that puts a function of
    its own in place of one of those (`os.path.realpath = ...`) does not change what the fence does."""
    import builtins
    function, module, kept = type(sealed), type(sys), dict(vars(builtins))

    def copy(space: dict, **others) -> dict:
        out: dict = {"__builtins__": kept}
        for k, v in space.items():
            if type(v) is function:
                f = function(v.__code__, out, k, v.__defaults__, v.__closure__)
                f.__kwdefaults__ = v.__kwdefaults__
                v = f
            elif type(v) is set:
                v = frozenset(v)
            if k != "__builtins__":
                out[k] = v
        out.update(others)
        return out

    own, path = module("os"), module("path")
    vars(own).update(vars(os))
    vars(path).update(copy(vars(os.path), os=own))
    own.path = path
    return copy(globals(), os=own)


STARTS = {"subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.startfile/2",
          "os.fork", "os.forkpty", "pty.spawn", "_winapi.CreateProcess", "_winapi.TerminateProcess", "os.killpg",
          "winreg.SetValue", "winreg.CreateKey", "winreg.DeleteKey", "winreg.DeleteValue", "winreg.SaveKey", "winreg.LoadKey",
          "winreg.ConnectRegistry", "sqlite3.load_extension", "sqlite3.enable_load_extension"}
INSIDE = {"gc.get_objects", "gc.get_referrers", "gc.get_referents", "sys._current_frames", "sys._current_exceptions"}
CHANGES = {"os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.utime", "os.chown", "shutil.rmtree"}
CHANGES_TWO = {"os.rename", "os.link", "os.symlink", "shutil.move", "_winapi.CreateJunction"}


def fence(files) -> None:
    real, frame = os.path.realpath, sys._getframe
    cwd, home = real("."), real(os.path.expanduser("~"))
    dirs = [real(d) for d in allowed_dirs()]
    temp = next((d for d in map(os.environ.get, ("TMPDIR", "TEMP", "TMP")) if d and os.path.isdir(d)), None)
    if temp is None:
        import tempfile
        temp = tempfile.gettempdir()
    if "tempfile" in sys.modules:
        sys.modules["tempfile"].tempdir = None
    # its own folder for temporary files, made when it is needed: other programs leave theirs beside it
    temp, made = os.path.join(real(temp), f"aleron-{os.getpid()}"), []
    os.environ.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), temp))
    python = [real(p) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, *sys.path, os.path.dirname(__file__)} if p]
    python += [os.path.join(home, p) for p in (  # (other parts of .cache hold the keys of programs)
        *(os.path.join(".cache", c) for c in ("torch", "matplotlib", "aleron", os.path.join("huggingface", "hub"),
                                              os.path.join("huggingface", "datasets"))),
        ".matplotlib", os.path.join("AppData", "Local", "aleron"))]
    system = [real(p) for p in ([os.environ.get("SYSTEMROOT") or "C:\\Windows"] if os.name == "nt" else (
        "/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys", "/dev", "/opt", "/nix", "/System", "/Library"))]
    given = {os.path.normcase(real(f)) for f in files}
    mine = [cwd, *dirs]
    hosts, known, asking, making = allowed_hosts(), set(), set(), set()
    patched, watched = [], []

    def text_of(x) -> str:
        """A path or a host as a str that is nothing else: a class of the program's own could answer differently each time."""
        if issubclass(type(x), str):
            return str.__getitem__(x, slice(None))
        if issubclass(type(x), (bytes, bytearray)):
            return bytes(bytearray.__getitem__(bytearray(x), slice(None))).decode("utf-8", "surrogateescape")
        raise Denied("capability denied: this is not the name of a file or a host")

    def path_of(p):
        if p is None or issubclass(type(p), int):
            return None
        p = text_of(p)
        return None if p.lower() in ("nul", "/dev/null", "\\\\.\\nul") else p

    def look(p, write: bool) -> None:
        p = path_of(p)
        if p is None:
            return
        if p.startswith(("\\\\", "//")) and not p.startswith("\\\\?\\"):
            raise Denied(f"capability denied: {p!r} is on the network")
        full = real(p)
        if not made and beneath(full, temp):
            made.append(1)
            os.mkdir(temp)
            import atexit
            import shutil
            atexit.register(shutil.rmtree, temp, ignore_errors=True)
        if os.path.normcase(full) in given and not write:
            return
        root = next((r for r in mine if beneath(full, r)), None)
        if secret(os.path.relpath(full, root) if root else full) and not (not root and any(
                beneath(full, r) for r in python) and full.endswith((".py", ".pyc", "cacert.pem"))):
            raise Denied(f"capability denied: {p!r} holds secrets")
        if write:
            if root:
                rel = os.path.relpath(full, root)
                if "__pycache__" in rel:
                    return
                if hidden(rel) or executable(rel) or source(rel) and os.path.exists(full):
                    raise Denied(f"capability denied: {p!r} is source code, an executable or a hidden file")
                return
            if beneath(full, temp) or any(beneath(full, r) for r in python) and "__pycache__" in full:
                return
            raise Denied(f"capability denied: {p!r} is outside the program's folder")
        if full.startswith("/proc/") and full.endswith(("/environ", "/mem")):
            raise Denied(f"capability denied: {p!r} holds secrets")
        if root is None and not any(beneath(full, r) for r in (temp, *python)) and (
                beneath(full, home) or not any(beneath(full, r) for r in system)):
            raise Denied(f"capability denied: {p!r} is outside the program's folder")

    def host_name(host) -> str:
        return "localhost" if host is None or host == "" else text_of(host).lower()

    def host_ok(host: str) -> bool:
        return host in hosts or host in known or host.startswith("127.") and all(ch in "0123456789." for ch in host)

    def connects(at) -> None:
        if at is None:
            return
        if not issubclass(type(at), tuple):
            raise Denied(f"capability denied: {at!r} leads to another program")       # a Unix socket, a pipe
        host = tuple.__getitem__(at, 0) if tuple.__len__(at) else None
        if issubclass(type(host), int) or not host_ok(host_name(host)):
            raise Denied(f"capability denied: network access to {host!r} (allow it with --allow-net)")

    def resolves(host: str) -> None:
        """The addresses of a host that is allowed are allowed."""
        import _socket
        import _thread
        me, ask = _thread.get_ident(), _socket.getaddrinfo
        if me in asking or host in LOOPBACK or host in known or type(ask) is not type(len) or ask.__name__ != "getaddrinfo":
            return
        asking.add(me)
        try:
            for info in ask(host, None):
                known.add(info[4][0])
        except OSError:
            pass
        finally:
            asking.discard(me)

    def database(name: str) -> None:
        """The file of an SQLite database, which may be a URL: file:../x.db?mode=ro"""
        if name in (":memory:", ""):
            return
        look(name, True)
        if name[:5].lower() == "file:":
            head, *rest = name[5:].split("#")[0].split("?")[0].split("%")
            at = head + "".join((chr(int(r[:2], 16)) if r[:2].isalnum() else "?") + r[2:] for r in rest)
            if at.startswith("//"):
                at = "/" + at[2:].partition("/")[2]
            if at[:1] == "/" and at[2:3] == ":":
                at = at[1:]
            if at not in (":memory:", ""):
                look(at, True)

    def authorize(action, name, *_) -> int:
        if action == 24:                     # attach 'x.db'; vacuum into 'x.db'
            try:
                if name is None:
                    return 1
                database(text_of(name))
            except PermissionError:
                return 1
        return 0

    def databases() -> None:
        """A connection to a database: what it opens later is looked at too."""
        import _sqlite3
        import _thread
        connect, limit = _sqlite3.connect, _sqlite3.Connection.set_authorizer

        def checked(database, *args, **kw):
            me = _thread.get_ident()
            making.add(me)
            try:
                c = connect(database if issubclass(type(database), (str, bytes)) else os.fspath(database), *args, **kw)
            finally:
                making.discard(me)
            limit(c, authorize)
            return c

        for m in (_sqlite3, *(sys.modules[n] for n in ("sqlite3", "sqlite3.dbapi2") if n in sys.modules)):
            m.connect = checked

    def asyncio_connects(events) -> None:
        """Windows' asyncio connects without an audit event."""
        proactor = events.IocpProactor
        connect, sendto = proactor.connect, proactor.sendto

        def checked(self, conn, address):
            connects(address)
            return connect(self, conn, address)

        def checked_sendto(self, conn, buf, flags=0, addr=None):
            connects(addr)
            return sendto(self, conn, buf, flags, addr)

        def connect_pipe(self, address):
            raise Denied(f"capability denied: {address!r} leads to another program")

        proactor.connect, proactor.sendto, proactor.connect_pipe = checked, checked_sendto, connect_pipe

    def program_calls() -> bool:
        """Does the program's own code load native code, and not a library for itself?"""
        f = frame(2)
        while f is not None and os.path.basename(os.path.dirname(f.f_code.co_filename)) == "ctypes":
            f = f.f_back
        if f is None or f.f_code.co_filename.startswith("<frozen"):
            return False
        at = os.path.normcase(os.path.abspath(f.f_code.co_filename))
        return at in given or any(beneath(at, r) for r in mine) and not any(beneath(at, r) for r in python if r not in mine)

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            p, mode, flags = args
            write = isinstance(mode, str) and any(ch in mode for ch in "wax+") or \
                not isinstance(mode, str) and isinstance(flags, int) and bool(
                    flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            look(p, write)
            if mode is None and os.name != "nt" and (p := path_of(p)) and ".." in p.split("/") and not p.startswith("/"):
                raise Denied(f"capability denied: {p!r} is outside the program's folder")        # (of which folder: dir_fd)
        elif event in CHANGES:
            look(args[0], True)
        elif event in CHANGES_TWO:
            for p in args[:2]:
                look(p, True)
        elif event in ("os.listdir", "os.scandir"):
            look(args[0], False)
        elif event == "socket.bind":
            at = args[1]
            if issubclass(type(at), tuple):
                host = text_of(tuple.__getitem__(at, 0)) if tuple.__len__(at) else ""
                if not (host.startswith("127.") or host in LOOPBACK):
                    raise Denied(f"capability denied: the program may not listen on {host!r}")
            else:
                look(at, True)
        elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            connects(args[1])
        elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"):
            host = args[0]
            if event == "socket.getnameinfo":
                host = tuple.__getitem__(host, 0)
            host = host_name(host)
            if not host_ok(host):
                raise Denied(f"capability denied: network access to {host!r} (allow it with --allow-net)")
            resolves(host)
        elif event == "socket.__new__":
            events = sys.modules.get("asyncio.windows_events")
            if events is not None and not patched:
                patched.append(1)
                asyncio_connects(events)
        elif event == "sqlite3.connect":
            import _thread
            if _thread.get_ident() not in making:
                raise Denied("capability denied: open a database with sqlite3.connect")
            database(text_of(args[0]))
        elif event == "import":
            if args[0] == "sqlite3" and not watched:
                watched.append(1)
                databases()
            if args[0] == "_tkinter":
                raise ImportError("capability denied: windows (tkinter) are drawn by Tcl, which can start programs")
        elif event == "webbrowser.open":
            raise Denied("capability denied: the program may not open a browser")
        elif event in STARTS or event == "os.kill" and args[0] != os.getpid():
            raise Denied(f"capability denied: the program may not start processes ({event})")
        elif event in INSIDE:
            raise Denied(f"capability denied: the program may not look inside Python ({event})")
        elif event == "_winapi.CreateFile":
            if not text_of(args[0]).startswith("\\\\.\\pipe\\pyc-"):           # (the pipes of multiprocessing)
                look(args[0], True)
        elif event.startswith("ctypes.") and program_calls():
            raise Denied(f"capability denied: the program may not call native code ({event})")

    if "sqlite3" in sys.modules:             # (the check has loaded it)
        watched.append(1)
        databases()
    sys.modules.pop("_tkinter", None)
    sys.modules.pop("tkinter", None)
    sys.addaudithook(hook)
