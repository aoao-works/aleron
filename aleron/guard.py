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
    if (drive or norm == ".." or norm.startswith("../")) and check_path(path):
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
    for k in list(os.environ):
        u = k.upper()
        if u not in KEEP and not u.startswith(KEEP_START) or any(
                w in u for w in ("TOKEN", "SECRET", "PASSW", "API_KEY", "APIKEY", "CREDENTIAL")):
            del os.environ[k]


class Denied(PermissionError):
    pass


def install(files=()) -> None:
    """From here on, this process stays in the working folder, on the allowed hosts, and starts nothing.
    files: what it may read elsewhere besides Python's own folders."""
    real = os.path.realpath
    cwd, home = real("."), real(os.path.expanduser("~"))
    dirs = [real(d) for d in allowed_dirs()]
    temp = next((d for d in map(os.environ.get, ("TMPDIR", "TEMP", "TMP")) if d and os.path.isdir(d)), None)
    if temp is None:
        import tempfile
        temp = tempfile.gettempdir()
        tempfile.tempdir = None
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
    hosts, known = allowed_hosts(), set()
    busy = [False]

    def path_of(p):
        if isinstance(p, int) or p is None:
            return None
        p = os.fsdecode(p)
        return None if p.startswith("\\\\.\\") or p in ("nul", "NUL", "/dev/null") else p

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
        mine = [cwd, *dirs]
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

    def host_ok(host) -> bool:
        host = host.decode("idna") if isinstance(host, bytes) else str(host or "localhost")
        return host.lower() in hosts or host.startswith("127.") or host in known

    def hook(event: str, args: tuple) -> None:
        if busy[0]:
            return
        if event == "open":
            p, mode, flags = args
            write = isinstance(mode, str) and any(ch in mode for ch in "wax+") or \
                not isinstance(mode, str) and isinstance(flags, int) and bool(
                    flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            busy[0] = True
            try:
                look(p, write)
            finally:
                busy[0] = False
        elif event in ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.link", "os.symlink", "os.truncate",
                       "os.chmod", "shutil.rmtree", "shutil.move"):
            busy[0] = True
            try:
                for p in args[:2] if event in ("os.rename", "os.link", "os.symlink", "shutil.move") else args[:1]:
                    look(p, True)
            finally:
                busy[0] = False
        elif event in ("os.listdir", "os.scandir", "sqlite3.connect"):
            busy[0] = True
            try:
                if args[0] not in (":memory:", ""):
                    look(args[0], event == "sqlite3.connect")
            finally:
                busy[0] = False
        elif event == "socket.bind":
            at = args[1]
            if isinstance(at, tuple) and at and not (str(at[0]).startswith("127.") or at[0] in LOOPBACK):
                raise Denied(f"capability denied: the program may not listen on {at[0]!r}")
        elif event == "webbrowser.open":
            raise Denied("capability denied: the program may not open a browser")
        elif event in ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
                       "os.startfile/2", "os.fork", "os.forkpty", "pty.spawn", "_winapi.CreateProcess",
                       "winreg.SetValue", "winreg.CreateKey", "winreg.DeleteKey"):
            raise Denied(f"capability denied: the program may not start processes ({event})")
        elif event in ("socket.getaddrinfo", "socket.gethostbyname"):
            host = args[0]
            if not host_ok(host):
                raise Denied(f"capability denied: network access to {host!r} (allow it with --allow-net)")
            busy[0] = True
            try:
                import socket
                for info in socket.getaddrinfo(host, None):
                    known.add(info[4][0])
            except OSError:
                pass
            finally:
                busy[0] = False
        elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            at = args[1]
            if isinstance(at, tuple) and at and not host_ok(at[0]):
                raise Denied(f"capability denied: network access to {at[0]!r} (allow it with --allow-net)")

    sys.addaudithook(hook)
