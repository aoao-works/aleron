"""What a running program may reach: files, hosts, processes, environment variables.

Two layers. The builtins (read_file, write_file, read_csv, save_model, load_model, http_get) ask `check_path` /
`check_url` first and turn a refusal into an `err(...)` value; rt.js has the same rules. `install` adds an audit
hook for programs that run Python code (`extern`, `aleron run x.py`): it stops the actions below whoever asks.

  files      reads and writes stay in the working folder; files that hold secrets (.ssh, .env, *.pem, ...) are
             refused even there; a program never writes a hidden file (.git/hooks, .vscode), code, what tells a build tool or
             an AI agent what to do, or over existing source text
  network    what the program itself listens on, and the hosts the person running it allows (--allow-net HOST); `localhost`
             is one of these: a proxy, a browser or Docker that listens there would carry anything anywhere
  processes  none
  environment  only the variables programs need (`keep_env`): no tokens, no keys

The person running the program widens this with --allow-dir DIR / --allow-net HOST, or in ~/.aleron/allow. The audit hook is a fence
against careless or injected code, not a sandbox: native code can step over it.
"""
from __future__ import annotations

import os
import sys

LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
DEVICES = {"con", "prn", "aux", "nul", *(f"{d}{k}" for d in ("com", "lpt") for k in range(10))}
SECRET_DIRS = {".ssh", ".aws", ".gnupg", ".kube", ".azure", ".docker", ".git"}
SECRET_NAMES = {".env", ".netrc", ".pgpass", ".npmrc", ".pypirc", ".git-credentials", "credentials", "credentials.json",
                *"""token.json auth.json client_secret.json service-account.json service_account.json kubeconfig
                application_default_credentials.json .htpasswd .s3cfg .boto .vault-token .dockercfg terraform.tfstate wp-config.php
                cookies.sqlite logins.json key4.db""".split(),
                *(f"id_{k}{e}" for k in ("rsa", "dsa", "ecdsa", "ed25519") for e in ("", ".pub")),
                *(f"secret{n}.{e}" for n in ("", "s") for e in ("json", "yml", "yaml", "toml"))}
SECRET_ENDS = (".pem", ".key", ".p12", ".pfx", ".kdbx", ".ppk", ".jks", ".keystore", ".ovpn", ".tfvars", ".p8", ".env")
# what runs when somebody opens it, or the next time that Python or another program starts here
EXECUTABLE = tuple("." + e for e in """exe dll com scr msi msp msix appinstaller application bat cmd ps1 psm1 psd1 ps1xml vbs vbe jse wsf wsh hta lnk url pif cpl scf inf reg rdp chm
    iso img vhd vhdx library-ms search-ms settingcontent-ms sh bash zsh fish csh ksh command desktop service plist scpt so dylib pyd node
    pth jar app xll xlam xlsm xltm docm dotm pptm iqy slk whl egg vsix py pyw pyc pyo pyz ipynb js mjs cjs jsx ts tsx ale rb php pl lua
    code-workspace sln csproj vbproj fsproj vcxproj props targets gradle mk cmake sublime-project tf psrc applescript""".split())
# ... and what tells a build tool or an AI agent what to do
INSTRUCTIONS = frozenset("""claude.md agents.md gemini.md skill.md copilot-instructions.md pyproject.toml setup.cfg tox.ini pytest.ini uv.toml
    requirements.txt package.json package-lock.json makefile gnumakefile justfile taskfile.yml taskfile.yaml dockerfile containerfile
    docker-compose.yml docker-compose.yaml compose.yml compose.yaml cmakelists.txt meson.build pom.xml procfile vagrantfile jenkinsfile
    rakefile gemfile cargo.toml build.rs composer.json deno.json deno.jsonc lefthook.yml lefthook.yaml opencode.json memory.md qwen.md conventions.md
    flake.nix shell.nix default.nix sconstruct sconscript wscript build.bazel module.bazel azure-pipelines.yml mise.toml pip.conf
    pip.ini pnpm-workspace.yaml desktop.ini autorun.inf netlify.toml wrangler.toml vercel.json nuget.config global.json bunfig.toml turbo.json
    nx.json jupyter_config.json pyvenv.cfg""".split())
SOURCE = tuple("." + e for e in "rs go c cc cpp h hpp java toml cfg ini lock".split())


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
    return path.lower().endswith(EXECUTABLE) or names_of(path)[-1] in INSTRUCTIONS


def source(path: str) -> bool:
    return path.lower().endswith(SOURCE)


_allow = None


def allow_list(kind: str, given: list) -> list:
    """What the person running the program allows. They may keep it in the file ~/.aleron/allow (lines such as `net example.com`,
    `dir D:/data`, `env NAME`, `lib h5py`); then whoever starts the program, an AI say, allows nothing more by its options."""
    global _allow
    if _allow is None:
        try:
            with open(os.path.join(os.path.expanduser("~"), ".aleron", "allow"), encoding="utf-8-sig") as f:
                _allow = [line.split("#")[0].split(None, 1) for line in f]
        except OSError:
            _allow = False
        except ValueError:                   # not text: nothing is allowed
            _allow = []
    return given if _allow is False else [x[1].strip() for x in _allow if len(x) == 2 and x[0] == kind]


def allowed_dirs() -> list:
    return allow_list("dir", [d for d in os.environ.get("ALERON_ALLOW_DIR", "").split(os.pathsep) if d])


def trusts_extern() -> bool:
    return bool(os.environ.get("ALERON_TRUST_EXTERN") and allow_list("extern", ["trust"]) == ["trust"])


def allowed_names(kind: str) -> set:
    """What the person running it allows besides: variables of the environment (ENV), libraries (LIB)."""
    return set(allow_list(kind.lower(), [n.strip() for n in os.environ.get("ALERON_ALLOW_" + kind, "").split(",") if n.strip()]))


def given_hosts() -> set:
    return {h.lower() for h in allow_list("net", [h.strip() for h in os.environ.get("ALERON_ALLOW_NET", "").split(",") if h.strip()])}


def allowed_hosts() -> set:
    return LOOPBACK | given_hosts()


def may_reach(host: str) -> bool:
    """Has the person running it allowed this host?"""
    given = given_hosts()
    return host in given or host in LOOPBACK and any(g in LOOPBACK or g.startswith(("localhost:", "127.0.0.1:")) for g in given)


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
    from .launch import cache_dir
    if beneath(real, os.path.realpath(cache_dir())):       # what `aleron run` will run
        return outside
    rel = os.path.relpath(real, root)
    if secret(path) or secret(rel):
        return f'capability denied: "{path}" holds secrets'
    if write:
        if hidden(rel):
            return f'capability denied: "{path}" is a hidden file or folder'
        if executable(rel):
            return f'capability denied: "{path}" is code or an instruction, which a program may not write'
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
        return "E0705", f"`{path}` is code, an instruction or a hidden file, which a program may not write"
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
SECRET_WORDS = ("TOKEN", "SECRET", "PASSW", "API_KEY", "APIKEY", "CREDENTIAL")
KEEP_START = ("PYTHON", "OMP_", "MKL_", "OPENBLAS_", "CUDA_", "TORCH_", "KMP_", "ALERON_", "NUMEXPR_")


def keep_env() -> set:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")         # (native code that sends and fetches: huggingface_hub can do without)
    gone = set()
    wanted = {n.upper() for n in allowed_names("ENV")}
    for k in list(os.environ):
        u = k.upper()
        if u in wanted:
            continue
        if u not in KEEP and not u.startswith(KEEP_START) or any(
                w in u for w in SECRET_WORDS):
            del os.environ[k]
            gone.add(u)
    if not (sys.stderr and sys.stderr.isatty()):             # an AI reads it: no bars that grow, no colours
        for k, v in (("HF_HUB_DISABLE_PROGRESS_BARS", "1"), ("HF_DATASETS_DISABLE_PROGRESS_BARS", "1"),
                     ("TF_CPP_MIN_LOG_LEVEL", "2"), ("NO_COLOR", "1")):
            os.environ.setdefault(k, v)
    first = getattr(sys.modules.get(os.name), "environ", {})         # what `os` made its own copy from
    for k in list(first):
        if (k.decode(errors="replace") if isinstance(k, bytes) else k).upper() in gone:
            del first[k]
    return gone


class Denied(PermissionError):
    def __str__(self) -> str:       # (shutil.rmtree gives it a file name, and then OSError's own says "[Errno None] None")
        return f"{self.args[0]}" if self.args else ""


def install(files=(), network: bool = True, writes=()) -> None:
    """From here on, this process stays in the working folder, on the allowed hosts, and starts nothing.
    files: what it may read elsewhere besides Python's own folders. network: is anything in it meant to connect?
    writes: files that it may write elsewhere."""
    ends.append(sealed()["fence"](files, network, writes))


ends: list = []


def leave(status: int) -> None:
    """What the process says when it ends."""
    for f in ends:
        f(status)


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

    def out_str(self):
        return f"{self.args[0]}"

    own, path = module("os"), module("path")
    vars(own).update(vars(os))
    vars(path).update(copy(vars(os.path), os=own))
    own.path = path
    # (a class of its own to raise: the program could give the one it knows an `__init__`, which would run in here)
    return copy(globals(), os=own, Denied=type("Denied", (PermissionError,), {"__str__": out_str}), public=Denied)


public = Denied
vet = None                                  # local.py: what is wrong with a file of the program?


def hidden_in(f):
    """f as something that has no `__closure__`, no `__globals__` and no `__code__`: whoever gets hold of it can call it and
    nothing else."""
    from _functools import _lru_cache_wrapper
    return _lru_cache_wrapper(f, 0, False, tuple)


def closed(f, name: str = ""):
    """f, for the program to call: neither the function nor an error that comes out of it leads to what the fence knows.
    The frame that an error shows is one of `call`, which has nothing but its arguments."""
    set_context = BaseException.__context__.__set__

    def inner(args, kw):
        try:
            return f(*args, **kw), None, None
        except Denied as ex:
            return None, None, str(ex)
        except BaseException as ex:
            BaseException.with_traceback(ex, None)
            set_context(ex, None)
            return None, ex, None

    def call(*args, _inner=None, _denied=None, **kw):
        out, ex, why = _inner(args, kw)
        if why is not None:
            raise _denied(why)
        if ex is not None:
            raise ex
        return out
    call = type(closed)(call.__code__, {"__builtins__": {}}, name or f.__name__)
    call.__kwdefaults__ = {"_inner": hidden_in(inner), "_denied": public}
    out = hidden_in(call)
    out.__name__ = out.__qualname__ = name or f.__name__
    out.__wrapped__ = type(closed)((lambda *args, **kw: 0 / 0).__code__, {"__builtins__": {}})      # (torch._dynamo asks for one)
    return out


# Audit events that are nobody's business, and those that are refused. What is in neither list and begins as events of
# Python itself do is refused too: what a later Python adds is not let through for being new.
QUIET = frozenset("""array.__new__ array._array_reconstructor builtins.id builtins.input builtins.input/result code.__new__
    cpython.run_command cpython.run_file cpython.run_interactivehook cpython.run_module cpython.run_startup cpython.run_stdin
    ctypes.get_errno ctypes.set_errno ctypes.get_last_error ctypes.set_last_error fcntl.fcntl fcntl.flock fcntl.lockf
    function.__new__ gc.get_stats marshal.dumps marshal.load mmap.__new__ msvcrt.get_osfhandle msvcrt.locking
    msvcrt.open_osfhandle object.__setattr__ object.__delattr__ os.add_dll_directory os.fwalk os.get_terminal_size os.listdrives
    os.listmounts os.listvolumes os.lockf os.memfd_create os.putenv os.unsetenv os.walk resource.prlimit resource.setrlimit
    shutil.chown shutil.copyfile shutil.copymode shutil.copystat shutil.copytree shutil.make_archive shutil.move
    shutil.unpack_archive signal.pthread_kill socket.gethostname socket.getservbyname socket.getservbyport socket.listen
    sqlite3.connect/handle sys._getframemodulename sys.excepthook
    sys.set_asyncgen_hook_finalizer sys.set_asyncgen_hook_firstiter sys.set_asyncgen_hooks_finalizer
    sys.set_asyncgen_hooks_firstiter sys.unraisablehook time.sleep _thread.start_joinable_thread _thread.start_new_thread
    winreg.EnumKey winreg.EnumValue winreg.ExpandEnvironmentStrings winreg.OpenKey/result winreg.PyHKEY.Detach
    winreg.QueryInfoKey""".split())
PYTHON = ("os.", "sys.", "gc.", "socket.", "ctypes.", "winreg.", "_winapi.", "msvcrt.", "fcntl.", "resource.", "signal.", "code.",
          "cpython.", "sqlite3.", "subprocess.", "pty.", "mmap.", "_thread.", "marshal.", "shutil.", "builtins.", "object.",
          "function.", "syslog.", "ensurepip.", "pdb.", "setopencodehook", "_posixsubprocess.", "_interpreters.")
# the parts of Python that get round the fence without a word, or that another program listens to
BARRED = frozenset("""_interpreters _xxsubinterpreters _interpqueues _interpchannels _tkinter winsound _testcapi _testinternalcapi
    _testlimitedcapi _testbuffer _ctypes_test _imp _remote_debugging readline _dbm _gdbm nis _msi msilib
    pycurl curl_cffi pythoncom pywintypes win32com win32api win32file win32pipe win32process win32service win32crypt win32clipboard
    comtypes wmi clr jpype psutil keyring browser_cookie3 pyautogui pynput pyperclip pywinauto mss scapy cffi""".split())
# libraries whose native code opens files and connections without an audit event
NATIVE_IO = frozenset("""h5py cv2 pyarrow polars lxml duckdb netCDF4 tables rasterio osgeo fiona pyogrio lmdb plyvel zmq grpc psycopg2
    psycopg pymssql oracledb MySQLdb pyodbc tensorflow onnxruntime soundfile sounddevice pyaudio av confluent_kafka pygit2 llama_cpp
    vllm jnius rpy2 julia catboost tokenizers sentencepiece faiss annoy hnswlib fasttext pygame gevent uvloop blosc2 rtree pypdfium2
    pymupdf fitz pikepdf deltalake connectorx kuzu lancedb chromadb torchaudio torchcodec highspy ortools marisa_trie ahocorasick hf_xet""".split())
# ... of which these read and write any file or talk to any machine: where no system stands behind the fence, not for a library either
# (pandas.compat.pyarrow.pa.OSFile). Libraries that can do without them do.
NATIVE_FREE = frozenset("""cv2 pyarrow polars lxml duckdb zmq grpc psycopg2 psycopg pymssql oracledb MySQLdb pyodbc tensorflow av confluent_kafka
    pygit2 gevent uvloop deltalake connectorx kuzu lancedb chromadb hf_xet pycurl""".split())
# Libraries whose native code works in memory, or opens what it opens where this file sees it. Another one is loaded only when
# one of these asks for it (pandas for pyarrow): nobody has looked at what it does.
NATIVE_OK = frozenset("""numpy scipy pandas sklearn matplotlib contourpy kiwisolver pil fonttools statsmodels skimage pywt bottleneck
    numexpr numba llvmlite torch torchvision torchtext functorch torchgen triton torch_scatter torch_sparse torch_cluster pyg_lib
    bitsandbytes xformers jax jaxlib ml_dtypes opt_einsum xgboost lightgbm safetensors transformers datasets huggingface_hub
    accelerate sentence_transformers tiktoken tiktoken_ext spacy thinc blis cymem murmurhash preshed srsly gensim hdbscan umap
    pynndescent wordcloud rapidfuzz levenshtein editdistance jellyfish shapely pyproj h3 cupy cvxpy osqp ecos scs clarabel qdldl
    gmpy2 mpmath flint sympy symengine cython numcodecs zarr soxr box2d ale_py gymnasium
    markupsafe yaml _yaml ruamel _ruamel_yaml regex orjson ujson simplejson msgpack rtoml tomli charset_normalizer chardet
    cryptography _cffi_backend bcrypt argon2 _argon2_cffi_bindings nacl crypto cryptodome pydantic_core pydantic rpds wrapt lazy_object_proxy
    aiohttp multidict yarl frozenlist propcache httptools websockets tornado greenlet sqlalchemy asyncpg hiredis bson pymongo google
    google_crc32c zstandard brotli _brotli lz4 snappy xxhash mmh3 blake3 crc32c cramjam bitarray pyroaring immutables pyrsistent pvectorc
    cytoolz lru ciso8601 pendulum rust_decimal selectolax datrie hypothesis coverage mypy mypyc librt
    ast_serialize nh3 comrak setproctitle zope persistent patsy formulaic narwhals seaborn plotly altair fastparquet dask xarray blib2to3 black""".split())
# what they have that does not: functions of their native code that send data, or take the names of files
NATIVE_NOT = frozenset("""LGBM_NetworkInit LGBM_NetworkInitWithFunctions LGBM_BoosterPredictForFile LGBM_DatasetDumpText
    XGCommunicatorInit XGTrackerCreate RabitInit""".split())
NATIVE_FILES = {"xgboost.core": (("Booster.save_model", True), ("Booster.load_model", False), ("DMatrix.save_binary", True),
                                 ("DMatrix.__init__", False)),
                "lightgbm.basic": (("Booster.save_model", True), ("Booster.__init__", False), ("Booster.predict", False),
                                   ("Dataset.save_binary", True), ("Dataset.__init__", False)),
                "safetensors": (("serialize_file", True),),
                "scipy.io._fast_matrix_market": (("mmread", False), ("mminfo", False), ("mmwrite", True)),
                "torchvision.io.image": (("read_file", False), ("write_file", True)),
                # (None: not at all. The screen; functions of any library)
                "PIL._imaging": (("grabscreen_win32", None), ("grabscreen_x11", None), ("grabclipboard_win32", None)),
                "_cffi_backend": (("load_library", None),)}
# who looks at the frames of an error or a generator, and does not hand them out
FRAMED = frozenset("""traceback.py inspect.py coroutines.py result.py debug.py hypothesis rich torch numba _pytest pytest exceptiongroup
    tornado werkzeug loguru stack_data""".split())
PICKLED = frozenset("""array builtins codecs _codecs collections copyreg datetime decimal fractions functools pathlib uuid zoneinfo
    numpy torch pandas scipy sklearn PIL __main__""".split())
PICKLED_BUILTINS = frozenset("""set frozenset list dict tuple int float complex str bytes bytearray bool object slice range""".split())
READ_KEYS = ("software\\microsoft\\windows\\currentversion\\internet settings", "software\\microsoft\\windows nt\\currentversion",
             "system\\currentcontrolset\\control\\nls", "system\\currentcontrolset\\control\\timezoneinformation",
             "hardware\\description\\system", "software\\python", "mime\\database", "software\\classes")


def fence(files, network: bool, writes) -> None:
    real, tracing = os.path.realpath, sys.gettrace
    code_type = type(os.path.realpath.__code__)
    cwd, home = real("."), real(os.path.expanduser("~"))
    dirs = [real(d) for d in allowed_dirs()]
    temp = next((d for d in map(os.environ.get, ("TMPDIR", "TEMP", "TMP")) if d and os.path.isdir(d)), None)
    if temp is None:
        import tempfile
        temp = tempfile.gettempdir()
    if "tempfile" in sys.modules:
        sys.modules["tempfile"].tempdir = None
    # its own folder for temporary files, made when it is needed: other programs leave theirs beside it
    above = real(temp)
    temp, made = os.path.join(above, f"aleron-{os.getpid()}-{os.urandom(3).hex()}"), []
    os.environ.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), temp))
    sys.dont_write_bytecode = True           # a program leaves nothing behind that another run of Python would load
    python: list = []
    for p in (sys.base_prefix, sys.prefix, sys.exec_prefix, os.path.dirname(os.path.abspath(__file__)), *sys.path):
        if p and not any(beneath(p, r) for r in python):
            python += {p, real(p)}
    python += [os.path.join(home, p) for p in (  # (other parts of .cache hold the keys of programs)
        *(os.path.join(".cache", c) for c in ("torch", "matplotlib", "aleron", os.path.join("huggingface", "hub"),
                                              os.path.join("huggingface", "datasets"))),
        ".matplotlib", *(os.path.join("AppData", "Local", c) for c in ("aleron", "matplotlib")))]
    system = [real(p) for p in ([os.environ.get("SYSTEMROOT") or "C:\\Windows"] if os.name == "nt" else (
        "/usr", "/lib", "/lib64", "/bin", "/etc", "/proc", "/sys", "/dev", "/opt", "/nix", "/System", "/Library"))]
    given = frozenset(os.path.normcase(real(f)) for f in files)
    written = frozenset(os.path.normcase(real(f)) for f in writes)
    mine, python, system = (cwd, *dirs), tuple(python), tuple(system)
    from .launch import cache_dir, kept_dir
    cache = real(cache_dir())                # what `aleron run` runs without another check
    kept = os.path.join(cache, "kept", os.path.basename(kept_dir(cwd)))
    passing, outputs, earlier = set(), set(), {}      # the fence's own files, while it uses one; files that this program, and those before it, wrote
    hosts, known, asking, near, limit = allowed_hosts(), set(), set(), given_hosts(), []
    sockets, probing, net = [], set(), []             # its own sockets (weak references)
    told: list = []                          # has it heard anything from outside?
    libs, pid = allowed_names("LIB"), str(os.getpid())
    patched, watched, walled, places, own = [], [], [], {}, set()     # own: the files and folders that it made
    moved, waits, theirs = [], [], set()     # theirs: files from before the program, that it gave another name
    writing = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND | getattr(os, "O_TEMPORARY", 0)
    from _thread import _count as threads, get_ident as ident

    # Python takes the fence down before it drops the last objects, and the `__del__` of one of these would run outside. So what
    # is left runs while the fence stands (wind_up, the last but one of what `atexit` calls), and then the process is over. (A
    # `partial`, since C calls that: no other thread can get in between.)
    import atexit
    from functools import partial
    from gc import collect, get_referents as referents
    from time import sleep, strftime         # (now: a program may put functions of its own in their place)
    from _weakref import ref
    try:
        from _lsprof import Profiler as counter
    except ImportError:
        counter = None
    if sys.platform == "darwin":
        from fcntl import fcntl
    from _io import BufferedRandom, BufferedWriter, TextIOWrapper
    files_ = (TextIOWrapper, BufferedWriter, BufferedRandom)
    over, said = partial(os._exit, 0), []

    class copier:
        def f(self): pass
    copier = copier()
    off, once = atexit.unregister, (type(len), type(sealed), type(copier.f))

    def unregister(f):
        if type(f) in once:                  # (another one could say that it is equal to anything)
            off(f)

    def wind_up() -> None:
        sys_ = sys.modules.get
        if not said and (hasattr(sys, "last_exc") or hasattr(sys, "last_value")):   # (3.11 has only last_value)
            leaves(1)
        try:
            if (w := sys_("weakref")) is not None:
                w.finalize._exitfunc()
            if (w := sys_("logging")) is not None:
                w.shutdown()
        except Exception:
            pass
        if threads() > len(waits):
            sleep(0.01)                          # (one that just ends)
        alone = threads() <= len(waits)
        its_own = [m.__dict__ for m in (sys_("__main__"), *list(sys.modules.values())) if type(m) is type(sys) and type(
            f := m.__dict__.get("__file__")) is str and f != __file__ and whose(f) == 2]
        todo, left = [(d, 4) for d in its_own], 10_000
        while todo and left:                 # files that nothing has closed
            x, deep = todo.pop()
            left -= 1
            k = type(x)
            if issubclass(k, files_):
                for kind in files_:
                    if issubclass(k, kind):
                        try:
                            kind.flush(x)
                        except Exception:
                            pass
            elif deep:
                d = x if k is dict else x.__dict__ if k is type or k.__module__ == "__main__" and hasattr(x, "__dict__") else None
                if len(x if d is None and k in (list, tuple) else d or ()) < 1000:
                    todo += [(y, deep - 1) for y in (d.values() if type(d) in (dict, type(type.__dict__)) else x if k in (list, tuple) else ())]
        x = d = todo = None
        if alone:                            # (as Python does it)
            for names in its_own:
                for k in list(names):
                    if type(k) is str and k != "__builtins__":
                        names[k] = None
            collect()
        for name in ("stdout", "stderr"):
            try:
                getattr(sys, name).flush()
            except Exception:
                pass

    def leaves(status) -> None:
        if type(status) is int:
            said.append(1)
            over.__setstate__((os._exit, ((status + 2**31) % 2**32 - 2**31,), {}, None))
    atexit.register(over)
    atexit.register(closed(wind_up))
    atexit.unregister = closed(unregister)
    for name in ("_clear", "_run_exitfuncs"):
        setattr(atexit, name, closed(lambda: None, name))

    def make_temp() -> None:
        made.append(1)
        os.mkdir(temp, 0o700)
        import atexit
        import shutil
        atexit.register(shutil.rmtree, temp, ignore_errors=True)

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

    def steady(p: str) -> None:
        """Another thread may change the working folder after this has been looked at: wherever it is, p must lead to the
        program's folder."""
        if not p.startswith(("/", "\\")) and (os.name == "nt" and p[1:2] == ":" and p[2:3] not in ("/", "\\") or
                                               ".." in names_of(os.path.normpath(p))):
            at = real(os.path.join(cwd, p))
            if p[1:2] == ":" or not any(beneath(at, r) for r in mine):
                raise Denied(f"capability denied: {p!r} after os.chdir: write the path from the program's folder")

    folders: dict = {}                       # where a folder really is. Until the program makes a link or moves something:
    stirred: list = []

    def own_file(path: str, flags: int):
        n = os.path.normcase(path)
        passing.add(n)
        try:
            return os.open(path, flags | getattr(os, "O_BINARY", 0), 0o600)
        finally:
            passing.discard(n)

    def own_folder(path: str) -> None:
        if not os.path.isdir(path):
            own_folder(os.path.dirname(path))
            n = os.path.normcase(path)
            passing.add(n)
            try:
                os.mkdir(path)
            finally:
                passing.discard(n)

    def keep_list() -> None:
        """In the end: which files are the work of programs (they need no copy when a program writes over them)."""
        try:
            own_folder(kept)
            at = os.path.join(kept, "made.txt")
            fd = own_file(at, os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if os.path.exists(at) and os.stat(at).st_size > 1 << 22 else os.O_APPEND))
            lines = []
            for n in outputs:
                try:
                    lines.append(f"{n}\t{os.stat(n).st_mtime_ns}\n")
                except OSError:
                    pass
            os.write(fd, "".join(lines).encode("utf-8", "surrogateescape"))
            os.close(fd)
        except OSError:
            pass

    def output(n: str) -> None:
        if not outputs:
            import atexit
            atexit.register(closed(keep_list))
        outputs.add(n)

    def by_program(full: str, n: str) -> bool:
        """Did a program write this file, and nobody else since?"""
        if n in outputs:
            return True
        try:
            if not earlier:
                earlier[""] = ""
                fd = own_file(os.path.join(kept, "made.txt"), os.O_RDONLY)
                data = []
                while part := os.read(fd, 1 << 20):
                    data.append(part)
                os.close(fd)
                earlier.update(line.split("\t") for line in b"".join(data).decode("utf-8", "surrogateescape").split("\n") if line.count("\t") == 1)
            return earlier.get(n) == str(os.stat(full).st_mtime_ns)
        except OSError:
            return False

    def keep(full: str, n: str) -> None:
        """A file that was there before the program, which is about to write over it: a copy, the first time."""
        try:
            if not os.path.isfile(full):
                return
            made = by_program(full, n)
            output(n)
            if made or not 0 < os.stat(full).st_size <= 1 << 26:
                return
            own_folder(kept)
            to = os.path.join(kept, strftime("%y%m%d-%H%M%S-") + os.path.basename(full))
            source = os.open(full, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            fd = own_file(to, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            while part := os.read(source, 1 << 20):
                os.write(fd, part)
            os.close(source)
            os.close(fd)
            n = os.path.normcase(kept)
            passing.add(n)
            try:
                names = sorted(x for x in os.listdir(kept) if x not in ("made.txt", "renamed.txt"))
            finally:
                passing.discard(n)
            for x in names[:-100]:                                       # (the last hundred)
                n = os.path.normcase(os.path.join(kept, x))
                passing.add(n)
                try:
                    os.remove(os.path.join(kept, x))
                finally:
                    passing.discard(n)
            os.write(2, f"note: overwrites {os.path.basename(full)}; the old one: {to}\n".encode())
        except OSError:
            pass

    def place(p: str) -> str:
        """real(p), which takes Windows 0.3 ms: of a file that is no link, by way of its folder."""
        full = os.path.abspath(p)
        folder, name = os.path.split(full)
        if os.name != "nt" or stirred or not name.isascii() or name[-1:] in " .~" or folder[1:3] != ":\\" or any(
                ch in name for ch in "~:*?<>|\""):
            return real(p)
        at = folders.get(folder)
        if at is None:
            at = folders[folder] = real(folder)
            if not os.path.isdir(at):
                del folders[folder]
        try:
            if os.lstat(full).st_file_attributes & 0x400:                # a link, a file in the cloud
                return real(p)
        except FileNotFoundError:
            pass
        except OSError:
            return real(p)
        return os.path.join(at, name)

    def pair(r: str) -> tuple:
        r = os.path.normcase(r)
        return r, r if r.endswith(os.sep) else r + os.sep

    def within(n: str, r: tuple) -> bool:
        return n == r[0] or n.startswith(r[1])
    roots, temp_at, cache_at = [(pair(r), r) for r in mine], pair(temp), pair(cache)

    def look(p, write: bool, database: bool = False, keeps: bool = True) -> None:
        p = path_of(p)
        if p is None or passing and os.path.normcase(p) in passing and ours(own_file, own_folder, keep):
            return
        if far(p):
            raise Denied(f"capability denied: {p!r} is on the network")
        if moved and threads() > len(waits):
            steady(p)
        full = place(p)
        n = os.path.normcase(full)
        if not made and within(n, temp_at):
            make_temp()
        if n in (written if write else given):
            return
        root = None
        for r, root_ in roots:
            if within(n, r):
                root = root_
                break
        if root and not told:
            told.append(1)
        if within(n, cache_at):
            raise Denied(f"capability denied: {p!r} is Aleron's own")
        rel = full[len(root):].lstrip(os.sep) or "." if root else full
        if secret(rel) and not (not root and any(
                beneath(full, r) for r in python) and full.endswith((".py", ".pyc", "cacert.pem"))):
            raise Denied(f"capability denied: {p!r} holds secrets")
        if write:
            if root:
                if not plain_name(p) and not database or hidden(rel) or executable(rel) or source(rel) and os.path.exists(full):
                    raise Denied(f"capability denied: {p!r} is code, an instruction or a hidden file")
                if not os.path.lexists(full):
                    own.add(n)
                    output(n)
                elif keeps and n not in outputs:
                    keep(full, n)
                return
            if beneath(full, temp):
                return
            raise Denied(f"capability denied: {p!r} is outside the program's folder")
        if full.startswith("/proc/") and (full.endswith(("/environ", "/mem")) or full.split("/")[2].isdigit() and full.split("/")[2] != pid):
            raise Denied(f"capability denied: {p!r} holds secrets")
        if root is None and not any(beneath(full, r) for r in (temp, *python)) and (
                beneath(full, home) or not any(beneath(full, r) for r in system)):
            raise Denied(f"capability denied: {p!r} is outside the program's folder")

    def host_name(host) -> str:
        return "localhost" if host is None or host == "" else text_of(host).lower()

    def host_ok(host: str) -> bool:
        return host in hosts or host in known or host.startswith("127.") and all(ch in "0123456789." for ch in host)

    def _socket_():
        """What is in the module _socket, as it was before the program could change it."""
        if not net:
            net.append(type(sys)("_socket"))
            import _socket
            vars(net[0]).update(vars(_socket))
        return net[0]

    def keeps(sock) -> None:
        if not any(r() is sock for r in sockets):
            sockets[:] = [r for r in sockets if r() is not None]
            sockets.append(ref(sock))

    def its_own(kind: int, host: str, port: int) -> bool:
        """Is this the address of a socket of the program itself?"""
        socket = _socket_().socket
        for r in sockets:
            s = r()
            try:
                at = socket.getsockname(s)
                if socket.type.__get__(s) & 15 == kind and at[1] == port and at[0] in (host, "0.0.0.0", "::"):
                    return True
            except (OSError, TypeError):
                pass
        return False

    def nearby(kind: int, v6: bool, at: tuple) -> None:
        """Other programs of this machine: the person running this one may allow them (--allow-net localhost)."""
        host, port = text_of(at[0]).lower(), at[1]
        if host in known or host in hosts and host not in LOOPBACK or near & (LOOPBACK | {f"{h}:{port}" for h in LOOPBACK}):
            return
        if host in ("localhost", "", "[::1]"):
            host = "::1" if v6 else "127.0.0.1"
        if not its_own(kind, host, port):
            raise Denied(f"capability denied: {host}:{port} is another program (only the person running this one may allow that)")

    def connects(at, kind: int = 0, v6: bool = False) -> None:
        if at is None:
            return
        if not issubclass(type(at), tuple):
            raise Denied(f"capability denied: {at!r} leads to another program")       # a Unix socket, a pipe
        host = tuple.__getitem__(at, 0) if tuple.__len__(at) else None
        if issubclass(type(host), int) or not host_ok(host_name(host)):
            raise Denied(f"capability denied: network access to {host!r} (only the person running it may allow that)")
        told.append(1)
        if kind:
            nearby(kind, v6 or ":" in host_name(host), at)

    def resolves(host: str) -> None:
        """The addresses of a host that is allowed are allowed."""
        _socket = _socket_()
        me, ask = ident(), _socket.getaddrinfo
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
        look(name, True, True)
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
        connect, methods = _sqlite3.connect, referents(_sqlite3.Connection.__dict__)[0]

        def checked(database, *args, **kw):
            if kw.get("factory", _sqlite3.Connection) is not _sqlite3.Connection or len(args) > 4 and args[4] is not _sqlite3.Connection:
                raise Denied("capability denied: sqlite3.connect(factory=...)")     # (it could hand the connection on before there is a limit)
            c = connect(database if issubclass(type(database), (str, bytes)) else os.fspath(database), *args, **kw)
            limit[0](c, authorize)
            return c

        def only_mine(*args, **kw):
            raise Denied("capability denied: set_authorizer")
        if not limit:
            limit.append(methods["set_authorizer"])
            limit.append(checked)
            methods["set_authorizer"] = closed(only_mine, "set_authorizer")    # (the program could take the fence's away)

        for m in (_sqlite3, *(sys.modules[n] for n in ("sqlite3", "sqlite3.dbapi2") if n in sys.modules)):
            m.connect = closed(checked, "connect")

    def overlapped(module) -> None:
        """Windows' asyncio connects without an audit event, by objects of this module. The class itself cannot be changed."""
        real, udp, pipe = module.Overlapped, module.WSAConnect, module.ConnectPipe
        about = frozenset(("address", "error", "event", "pending"))
        may = frozenset(n for n in dir(real) if n[:1] != "_")

        def find(self, name):
            if name not in may:
                raise AttributeError(name)
            return call(self.do, name) if name in about else partial(call, self.do, name)
        Overlapped = type("Overlapped", (), {"__getattr__": closed(find, "__getattr__")})

        def make(*args):
            ov = real(*args)

            def do(name, *args):
                try:
                    if type(name) is not str or name not in may:
                        return None, None, "capability denied"
                    if name in ("ConnectEx", "WSASendTo"):
                        connects(plain(args[-1]), 1 if name == "ConnectEx" else 2)
                    x = getattr(ov, name)
                    return x if name in about else x(*args), None, None
                except Denied as ex:
                    return None, None, str(ex)
                except BaseException as ex:
                    return None, BaseException.with_traceback(ex, None), None
            out = Overlapped()
            out.do = hidden_in(do)
            return out

        def call(do, *args, _denied=None):
            out, ex, why = do(*args)
            if why is not None:
                raise _denied(why)
            if ex is not None:
                raise ex
            return out
        call = type(call)(call.__code__, {"__builtins__": {}})
        call.__kwdefaults__ = {"_denied": public}
        call = hidden_in(call)

        def connect(handle, address):
            address = plain(address)
            connects(address, 2)
            return udp(handle, address)

        def connect_pipe(address):
            raise Denied(f"capability denied: {text_of(address)!r} leads to another program")
        module.Overlapped, module.WSAConnect, module.ConnectPipe = closed(make), closed(connect), closed(connect_pipe)

    def torch_files(native) -> None:
        """PyTorch opens some files itself, without an audit event."""
        def checked(cls, write):
            begin = cls.__init__

            def init(self, at, *args, **kw):
                if issubclass(type(at), (str, bytes)):
                    look(at, write)
                begin(self, at, *args, **kw)
            return type(cls.__name__, (cls,), {"__init__": closed(init, "__init__")})
        for name, write in (("PyTorchFileReader", False), ("PyTorchFileWriter", True)):
            if hasattr(native, name):
                setattr(native, name, checked(getattr(native, name), write))

        def looked(f, write):
            def call(*args, **kw):
                for a in (*args, *kw.values()):
                    if issubclass(type(a), (str, bytes)):
                        if write is None:
                            raise Denied("capability denied: the processes of torch.distributed")
                        look(a, write)
                return f(*args, **kw)
            return closed(call, getattr(f, "__name__", ""))
        torch = sys.modules["torch"]
        for path, write in (("from_file", True), ("UntypedStorage.from_file", True), ("jit.save", True), ("jit.load", False),
                            ("_C.import_ir_module", False), ("_C.ScriptModule.save", True), ("_C.ScriptFunction.save", True),
                            ("_C._distributed_c10d.TCPStore", None), ("_C._distributed_c10d.FileStore", None),
                            ("distributed.TCPStore", None), ("distributed.FileStore", None),
                            ("_C._autograd._ProfilerResult.save", True),
                            ("_C.ScriptModule._save_for_mobile", True), ("_C._load_for_lite_interpreter", False)):
            *where, name = path.split(".")
            at = torch
            for w in where:
                at = getattr(at, w, None)
            f = getattr(at, name, None)
            if f is not None:
                try:
                    setattr(at, name, looked(f, write) if at.__class__ is not type or path[:2] == "_C" else staticmethod(looked(f, write)))
                except (TypeError, AttributeError):
                    pass

    def native_files(module) -> None:
        """What the native code of this library opens by name."""
        for path, write in NATIVE_FILES[module.__name__]:
            at, _, name = path.rpartition(".")
            at = getattr(module, at, None) if at else module
            if (f := getattr(at, name, None)) is not None:
                setattr(at, name, ask(f, write))
        if module.__name__ == "torchvision.io.image":
            at = sys.modules["torch"].ops.image
            for name, write in NATIVE_FILES[module.__name__]:
                if hasattr(at, name):
                    setattr(at, name, ask(getattr(at, name), write))

    def ask(f, write: bool):
        def call(*args, **kw):
            if write is None:
                raise Denied(f"capability denied: the program may not do this ({f.__name__})")
            for a in (*args[:2], *(kw[k] for k in ("fname", "filename", "model_file", "data", "path", "source", "target") if k in kw)):
                if not issubclass(type(a), (str, bytes)) and hasattr(type(a), "__fspath__"):
                    a = os.fspath(a)
                if issubclass(type(a), str):
                    look(text_of(a).split("?format=")[0], write)
            return f(*args, **kw)
        out = closed(call, f.__name__)
        out.__doc__ = f.__doc__
        return out

    def veiled() -> None:
        """Keys in what the program prints are covered: an AI reads it."""
        for name in ("stdout", "stderr"):
            try:
                out = getattr(sys, name)
                if not out.isatty():
                    veiled_one(name, out, out.buffer.raw, sys.modules["io"].RawIOBase)
            except (AttributeError, KeyError, ValueError):
                pass

    def veiled_one(name, out, raw, RawIOBase) -> None:
        starts = tuple(x.encode() for x in """AKIA ASIA ghp_ gho_ ghu_ ghs_ ghr_ github_pat_ sk- sk_live xox AIza glpat- hf_ npm_ pypi-
                 rk_live SG. -----BEGIN eyJ ://""".split()) + (b"\xf3\xa0", b"\xef\xb8", *(chr(x).encode() for x in (*range(0x202a, 0x202f), *range(0x2066, 0x206a))), *(b"\x1b" + x for x in (
                     b"]", b"P", b"_", b"^", b"X")))
        values = [v.encode().decode("latin-1") for n in allowed_names("ENV") if any(w in n.upper() for w in SECRET_WORDS) and len(v := os.environ.get(n, "")) > 7]

        def write(self, b, kept=(out, getattr(sys, f"__{name}__"))):     # (which keeps the old ones open)
            if not (told or values):
                return raw.write(b)
            data = bytes(b)
            if values or any(x in data for x in starts):
                from .veil import veil
                new = veil(data, values)
                if new is not data:
                    left = memoryview(new)
                    while left:
                        left = left[raw.write(left) or 0:]
                    return len(data)
            return raw.write(data)
        kind = type("Output", (RawIOBase,), {"write": closed(write), "writable": closed(lambda self: True),
                                             "fileno": closed(lambda self: raw.fileno())})
        io = sys.modules["io"]
        out.flush()
        # (UTF-8, as standard output is: in cp1252 the letters no font shows would come out as text, `\U000e0072`, past the veil)
        new = io.TextIOWrapper(io.BufferedWriter(kind()), "utf-8", out.errors, None if os.name == "nt" else "\n", out.line_buffering, out.write_through)
        setattr(sys, name, new)
        setattr(sys, f"__{name}__", new)         # (which keeps it open: sys.stdout = io.TextIOWrapper(sys.stdout.buffer))

    def no_bars(tqdm) -> None:
        """A bar that grows is thousands of tokens to the AI that reads it. (It counts all the same: `pbar.n`.)"""
        show = tqdm.display

        def display(self, *args, **kw):
            if getattr(self.fp, "_wrapped", self.fp) is not sys.stderr or sys.stderr.isatty():
                return show(self, *args, **kw)
        tqdm.display = closed(display)

    def find_spec(name, path=None, target=None):
        if name not in NATIVE_FILES and name not in ("_overlapped", "tqdm.std"):
            return None
        spec = finder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                if name == "_overlapped":
                    overlapped(module)
                elif name == "tqdm.std":
                    no_bars(module.tqdm)
                else:
                    native_files(module)
            spec.loader.exec_module = closed(exec_module)
        return spec

    finder = sys.modules["_frozen_importlib_external"].PathFinder
    later = type("Later", (), {"find_spec": staticmethod(closed(find_spec))})

    def wall() -> None:
        """What the system itself refuses from now on, whatever native code does."""
        if not walled:
            walled.append(1)
            from .kernel import lock
            if os.name != "nt":
                try:
                    os.makedirs(os.path.dirname(kept), exist_ok=True)
                except OSError:
                    pass
            lock((*mine, *python, *system), (*mine, temp, os.path.dirname(kept), *map(os.path.dirname, written)), given, network, above)

    # ---- who asks: the code of the program (and what it makes run), or a library for itself
    def whose(file: str) -> int:
        """0: a library, 1: code that runs the functions it is given, 2: the program, 3: a part of ctypes, 4: Python's own loader."""
        k = places.get(file)
        if k is None:
            at = os.path.normcase(os.path.abspath(file))
            folder, last = os.path.split(at)
            if file.startswith("<frozen"):
                k = 4
            elif file.startswith("<") or at in given or any(beneath(at, r) for r in mine) and not any(
                    beneath(at, r) for r in python if r not in mine):
                k = 2
            elif os.path.basename(folder) == "ctypes" or last in ("ctypeslib.py", "_ctypeslib.py"):
                k = 3
            else:
                k = int(last in ("thread.py", "threading.py", "functools.py", "contextlib.py", "mock.py", "inspect.py", "bdb.py",
                                 "pdb.py", "timeit.py", "runpy.py", "sched.py", "events.py", "base_events.py", "pool.py", "case.py",
                                 "profile.py", "cprofile.py", "code.py", "codeop.py", "pydoc.py", "trace.py", "reprlib.py") and package(file) != "_pytest")
            places[file] = k
            if last == "inspect.py" and k == 1:
                places["inspect"] = file
        return k

    def program_calls() -> bool:
        """Does the program's own code load native code, and not a library for itself?"""
        f = up(3)
        while f is not None and whose(f.f_code.co_filename) == 3:
            f = f.f_back
        return f is None or whose(f.f_code.co_filename) in (1, 2)          # (None: atexit calls it)

    def climber(own: list):
        while True:
            deep, out = yield
            f = own[0]
            while deep:
                deep -= 1
                f = f.f_back
            out.append(f)
            f = out = None
    climbers = []
    for _ in range(100):
        g, at = None, []
        g = climber(at)
        at.append(g.gi_frame)
        next(g)
        climbers.append(g.send)

    def up(deep: int):
        """sys._getframe(deep) of who calls this, which has an audit event. (Between "this one is mine" and that event the program could
        get in: the `__del__` of something that is collected just then. A generator that runs knows who called it, without any.)"""
        out: list = []
        try:
            send = climbers.pop()
            send((deep + 3, out))
        except (IndexError, AttributeError):
            raise Denied("capability denied: too deep") from None
        climbers.append(send)
        return out[0]

    def ours(*these) -> bool:
        """Is this the event of something that one of these functions does?"""
        f = up(0)
        while f is not None and not (f.f_code.co_name == "hook" and f.f_code.co_filename == __file__):
            f = f.f_back
        f = f and f.f_back
        return f is not None and any(f.f_code is g.__code__ for g in these)

    def asks() -> bool:
        """Is it the program that does what this is the event of? (Called by a function that `hook` calls.)"""
        return whose(up(3).f_code.co_filename) in (1, 2)

    def importer() -> int:
        f = up(3)
        while f is not None and whose(f.f_code.co_filename) == 4:
            f = f.f_back
        return 0 if f is None else whose(f.f_code.co_filename)

    def refuse(event, args):
        raise Denied(f"capability denied: the program may not do this ({event})")

    def starts(event, args):
        raise Denied(f"capability denied: the program may not start processes ({event})")

    def inside(event, args):
        if event == "gc.get_referents" and ours(databases):
            return
        raise Denied(f"capability denied: the program may not look inside Python ({event})")

    def monitors(event, args):
        """(It would see what the fence's functions call. The profiler counts only.)"""
        f = args[0]
        if f is not None and not (type(f) is type(len) and any(k is counter for k in type.__dict__["__mro__"].__get__(type(f.__self__)))):
            inside(event, args)

    def debugs(event, args):
        """doctest makes a debugger, which it does not use, and sets the tracing of what there was: none."""
        f = up(2)
        if event == "pdb.Pdb":
            f = f.f_back
        if f is None or f.f_code.co_filename != getattr(sys.modules.get("doctest"), "__file__", 0) or tracing is not sys.gettrace or tracing():
            inside(event, args)

    def opens(event, args):
        p, mode, flags = args
        write = isinstance(mode, str) and any(ch in mode for ch in "wax+") or \
            not isinstance(mode, str) and isinstance(flags, int) and bool(flags & writing)
        look(p, write, False, not isinstance(mode, str) or "a" not in mode or "+" in mode)
        if mode is None and os.name != "nt" and (p := path_of(p)) and ".." in p.split("/") and not p.startswith("/"):
            raise Denied(f"capability denied: {p!r} is outside the program's folder")        # (of which folder: dir_fd)

    def folder_of(fd) -> str:
        try:
            if sys.platform == "darwin":
                return fcntl(fd, 50, bytes(1024)).split(b"\0")[0].decode("utf-8", "surrogateescape")
            return os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            raise Denied("capability denied: which folder is this?") from None

    def from_folder(f):
        """os.open("x", flags, dir_fd=fd) and the like: the audit event does not say of which folder x is meant."""
        at = 1 if f.__name__ == "symlink" else 0

        def do(*args, **kw):
            for k in ("dir_fd", "src_dir_fd", "dst_dir_fd"):
                fd = kw.get(k)
                if fd is not None:
                    n = 1 if k == "dst_dir_fd" else at
                    p = text_of(os.fspath(args[n])) if n < len(args) else "/"
                    if type(fd) is not int or "/" in p or p in (".", ".."):
                        raise Denied(f"capability denied: {p!r} in a folder that is open")
                    look(os.path.join(folder_of(fd), p), f.__name__ != "open" or type(args[1]) is not int or bool(args[1] & writing),
                         False, f.__name__ not in ("unlink", "remove", "rmdir") and k != "src_dir_fd")
            return f(*args, **kw)
        return closed(do, f.__name__)

    def changes(event, args):
        look(args[0], True)

    def changes_two(event, args):
        stirred.append(1)
        if event == "os.symlink" and ".." in names_of(text_of(args[0])):     # (from where?)
            raise Denied("capability denied: a link to `..`")
        look(args[0], True)
        look(args[1], True)

    def renamed(full: str, p: str) -> str | None:
        """Data that was there before may have another name, if there is nothing of that name: it is not the program's for that. Its old
        name is written down."""
        to = place(p)
        n = os.path.normcase(to)
        if os.path.islink(full) or os.path.lexists(to) and n != full or not any(within(full, r) and within(n, r) for r, _ in roots):
            return None
        try:
            own_folder(kept)
            fd = own_file(os.path.join(kept, "renamed.txt"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
            os.write(fd, f"{full}\t{to}\n".encode("utf-8", "surrogateescape"))
            os.close(fd)
        except OSError:
            return None
        return n

    def removes(event, args):
        """Data that was there before the program is not the program's to remove."""
        if event != "os.remove":
            stirred.append(1)
        if event == "shutil.rmtree" and not issubclass(type(args[0]), (str, bytes)):     # (a Path: what it removes is looked at)
            return
        p = path_of(args[0])
        fd = args[1] if event != "os.rename" and len(args) > 1 else args[2] if event == "os.rename" and len(args) > 2 else -1
        at = p
        if issubclass(type(fd), int) and fd >= 0 and p is not None:         # in the folder that is open as fd
            at = os.path.join(folder_of(fd), p)
        after = None
        if at is not None:
            if moved and threads() > len(waits):
                steady(at)
            full = os.path.normcase(os.path.join(real(os.path.dirname(os.path.abspath(at))), os.path.basename(os.path.abspath(at))))
            if full in passing and ours(own_file, own_folder, keep):
                return
            theirs_ = [t for t in theirs if beneath(t, full)] if theirs and event != "shutil.rmtree" else ()
            made_ = not theirs_ and by_program(full, full)
            look(full, True, False, False)
            own_one = full
            while event not in ("os.rmdir", "shutil.rmtree") and not made_ and (theirs_ or own_one not in own and not beneath(own_one, temp)):
                up_one = os.path.dirname(own_one)     # (of a folder: what is in it is looked at too)
                if up_one == own_one:
                    if event == "os.rename" and type(fd) is int and fd == -1 and args[3:] in ((), (-1,)) and os.path.isfile(full):
                        after = renamed(full, path_of(args[1]))
                    if after is None:
                        raise Denied(f"capability denied: {p!r} was there before the program, which may not remove it")
                    break
                own_one = up_one
        if event == "os.rename":
            look(args[1], True)
            if after:
                own.discard(after)
                outputs.discard(after)
                theirs.discard(full)
                theirs.add(after)

    def reads(event, args):
        look(args[0], False)

    def moves(event, args):
        """os.chdir: never between the look at a name and its use (by a thread, a signal, a `__del__`)."""
        look(args[0], False)
        p = path_of(args[0])
        if p is not None and (root := next((r for r in mine if beneath(real(p), r)), None)) and hidden(os.path.relpath(real(p), root)):
            raise Denied(f"capability denied: {p!r} is a hidden folder")
        if threads() > len(waits):
            sleep(0.02)                          # (one that just ends)
            if threads() > len(waits):
                raise Denied("capability denied: os.chdir in a program of several threads: write the paths from the program's folder")
        f, k = up(0), 0
        while f is not None:
            k += f.f_code.co_filename == __file__ and f.f_code.co_name == "hook"
            f = f.f_back
        if k > 1:
            raise Denied("capability denied: os.chdir in the middle of something else")
        moved.append(1)

    def copies(event, args):
        look(args[0], False)
        look(args[1], True)

    def probe(sock, at: tuple) -> None:
        """Windows lets two programs have one address, if the second asks for it."""
        _socket = _socket_()
        me, host, port = ident(), *at[:2]
        if os.name != "nt" or not port or me in probing:
            return
        kind = _socket.socket.type.__get__(sock) & 15
        if not any(its_own(kind, h, port) for h in (host, "127.0.0.1", "::1")):
            probing.add(me)
            try:
                s = _socket.socket(_socket.socket.family.__get__(sock), kind)
                try:
                    s.setsockopt(_socket.SOL_SOCKET, _socket.SO_EXCLUSIVEADDRUSE, 1)
                    s.bind(at)
                finally:
                    s.close()
            finally:
                probing.discard(me)

    def binds(event, args):
        at = args[1]
        if issubclass(type(at), tuple):
            host = text_of(tuple.__getitem__(at, 0)) if tuple.__len__(at) else ""
            if not (host.startswith("127.") or host in LOOPBACK):
                raise Denied(f"capability denied: the program may not listen on {host!r}")
        else:
            look(at, True)

    def sends(event, args):
        connects(args[1])

    def network_of(event, sock, at) -> None:
        _socket = _socket_()
        of = _socket.socket
        if ident() in probing:
            return
        if event == "socket.bind":
            probe(sock, at)
        elif at is not None:
            nearby(of.type.__get__(sock) & 15, of.family.__get__(sock) == _socket.AF_INET6, at)
        keeps(sock)

    def asks_host(event, args):
        host = args[0]
        if event == "socket.getnameinfo":
            host = tuple.__getitem__(host, 0)
        host = host_name(host)
        if not host_ok(host):
            raise Denied(f"capability denied: network access to {host!r} (only the person running it may allow that)")
        resolves(host)

    def new_socket(event, args):
        family, kind = args[1:3]
        if not (family in (-1, 1, 2) or family == int(_socket_().AF_INET6)) or kind != -1 and kind & 15 > 2:
            raise Denied("capability denied: only TCP and UDP sockets")

    def connects_db(event, args):
        if not limit or not ours(limit[1]):
            raise Denied("capability denied: open a database with sqlite3.connect")
        database(text_of(args[0]))

    def imports(event, args):
        name, at = args[0], args[1]
        if at is None:
            top = name.partition(".")[0]
            if top in ("sqlite3", "_sqlite3"):
                if not watched:
                    watched.append(1)
                    databases()
            elif top in ("socket", "_socket"):
                _socket_()
            elif top in NATIVE_IO and top not in libs and (top in NATIVE_FREE and sys.platform != "linux" or importer() == 2):
                raise ImportError(f"capability denied: `{top}` opens files that nobody watches (only the person running it may allow that)")
            elif top in BARRED or name == "concurrent.interpreters" or top == "_overlapped" and importer() == 2:
                raise ImportError(f"capability denied: the program may not use `{name}`")
            if name in NATIVE_FILES or name in ("_overlapped", "tqdm.std"):
                found = sys.meta_path
                if not issubclass(type(found), list) or not list.__len__(found) or list.__getitem__(found, 0) is not later:
                    list.insert(found, 0, later)       # (who took it away?)
        else:                                # native code: never a file that the program could have written
            if name == "_overlapped":
                patched.append(1)
                if importer() == 2 or len(patched) > 1:
                    raise ImportError(f"capability denied: the program may not use `{name}`")
            vetted(text_of(at))
            at = real(text_of(at))
            if os.name == "nt" and not beneath(at, python[0]):
                wall()                       # (Python's own native code starts nothing without an audit event)
            if beneath(at, temp) or any(beneath(at, r) for r in mine) and not any(beneath(at, r) for r in python if r not in mine):
                raise Denied(f"capability denied: {at!r} is native code in the program's folder")

    def package(file: str) -> str:
        """The library that this file is a part of."""
        parts = file.replace("\\", "/").lower().split("/")
        at = next((k for k in range(len(parts) - 1, 0, -1) if parts[k - 1] in ("site-packages", "dist-packages")), None)
        return parts[at].partition(".")[0] if at else ""

    def vetted(at: str) -> None:
        top = package(at)
        if not top or top in NATIVE_OK or top.endswith("__mypyc") or any(top == x.lower() for x in libs):
            return
        f = up(2)
        while f is not None and whose(f.f_code.co_filename) != 2 and package(f.f_code.co_filename) not in NATIVE_OK:
            f = f.f_back
        if f is None or whose(f.f_code.co_filename) == 2:
            raise ImportError(f"capability denied: the native code of `{top}` may do what nobody watches (only the person "
                              f"running it may allow that)")

    def native(event, args):
        if event == "ctypes.dlsym" and len(args) > 1 and args[1] in NATIVE_NOT:
            refuse(event, args)
        if event == "ctypes.dlopen" and args and issubclass(type(args[0]), str) and any(ch in args[0] for ch in "\\/"):
            imports("import", ("", args[0]))
        if program_calls():
            raise Denied(f"capability denied: the program may not call native code ({event})")

    def runs(event, args):
        if asks():
            raise Denied(f"capability denied: the program may not run code that it makes itself ({event})")

    def compiles(event, args):
        if whose(up(2).f_code.co_filename) == 2:
            raise Denied("capability denied: the program may not run code that it makes itself (compile)")

    def executes(event, args):
        by = whose(up(2).f_code.co_filename)
        if by == 2:
            raise Denied("capability denied: the program may not run code that it makes itself (exec)")
        code = args[0]
        if by != 4 and vet and type(code) is code_type and code.co_filename[-3:] == ".py" and whose(code.co_filename) == 2 and (
                os.path.normcase(real(code.co_filename)) not in given and os.path.isfile(code.co_filename) and (bad := vet(code.co_filename)[1])):
            raise Denied(f"capability denied: {bad}")        # (pytest loads the files of tests itself)

    def code_set(event, args):
        if args[1] in ("__code__", "__closure__", "__globals__") and asks():
            inside(event, args)

    def frames(event, args):
        """A frame leads to what the fence itself knows. Who shows an error message gets one."""
        if event != "sys._getframe" and args[1] not in ("tb_frame", "gi_frame", "cr_frame", "ag_frame"):
            return
        f = up(2)
        while f.f_back is not None and f.f_code.co_filename == places.get("inspect"):
            f = f.f_back
        file = f.f_code.co_filename
        if whose(file) == 1 and places.get("inspect") == file:           # (met for the first time)
            return frames(event, args)
        if event == "object.__getattr__" and os.path.basename(file) not in FRAMED and package(file) not in FRAMED and (
                not beneath(os.path.abspath(file), os.path.dirname(os.path.abspath(__file__)))):
            inside(event, args)              # (what any name is looked up for: string.Formatter, a template)
        if whose(file) in (1, 2) or os.path.basename(file) in ("traceback.py", "__init__.py") and f.f_code.co_name in (
                "walk_tb", "walk_stack", "currentframe") and f.f_back and f.f_back.f_code.co_filename != file:
            inside(event, args)

    def unpickles(event, args):
        module, name = args
        top = module.partition(".")[0]
        if top not in PICKLED or top == "builtins" and name not in PICKLED_BUILTINS or top == "functools" and name != "partial":
            if asks_for_code(module):
                raise Denied(f"capability denied: `{module}.{name}` in a pickle")

    def asks_for_code(module: str) -> bool:
        at = getattr(sys.modules.get(module), "__file__", None)
        return at is None or whose(at) == 0

    def registry(event, args):
        if event == "winreg.ConnectRegistry":        # (dateutil asks this machine for its time zone)
            if args[0]:
                refuse(event, args)
            return
        key, sub = args[0], args[1]
        if issubclass(type(key), int) and key != 0x80000000 and not (sub and sub.lower().startswith(READ_KEYS)):
            raise Denied(f"capability denied: the registry ({sub!r})")

    def asks_windows(event, args):       # (`platform` asks which Windows this is; anything else could be an environment variable)
        if type(args[0]) is not str or not args[0].endswith((" FROM Win32_OperatingSystem", " FROM Win32_Processor")):
            refuse(event, args)

    def new_file(event, args):
        # (or the pipe between two threads of a ThreadPool, which has the number of this process in its name)
        own = f"\\\\.\\pipe\\pyc-{os.getpid()}-"
        name = args[0]
        if event == "_winapi.CreateNamedPipe" and type(name) is str and not name.startswith(("\\", "/")):
            # (Python 3.11.9 and before give the name's bytes as if they were UTF-16: `\\.\pipe\zz` comes as '\u5c5c...')
            name = name.encode("utf-16-le", "surrogatepass").split(b"\0")[0].decode("latin-1")
        rest = name[len(own):].split("-") if type(name) is str and name.startswith(own) else ()
        # (multiprocessing.connection: pyc-<process>-<count>-<8 of tempfile's letters, digits and _; from 3.15 16 hex digits>)
        if not (len(rest) == 2 and rest[0].isdigit() and 0 < len(rest[1]) <= 32 and all(c in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in rest[1])):
            look(name, True)

    def kills(event, args):
        if args[0] != os.getpid():
            starts(event, args)

    def browser(event, args):
        raise Denied("capability denied: the program may not open a browser")

    table: dict = dict.fromkeys(QUIET)
    for do, events in (
            (opens, "open"),
            (removes, "os.remove os.rmdir os.rename shutil.rmtree"),
            (changes, "os.mkdir os.truncate os.chmod os.utime os.chown os.chflags os.setxattr os.removexattr "
                      "os.mkfifo os.mknod tempfile.mkstemp tempfile.mkdtemp"),
            (changes_two, "os.link os.symlink _winapi.CreateJunction"),
            (reads, "os.listdir os.scandir os.getxattr os.listxattr"), (moves, "os.chdir"),
            (copies, "_winapi.CopyFile2"), (new_file, "_winapi.CreateFile _winapi.CreateNamedPipe"),
            (binds, "socket.bind"), (sends, "socket.connect socket.sendto socket.sendmsg"),
            (asks_host, "socket.getaddrinfo socket.gethostbyname socket.gethostbyaddr socket.getnameinfo"),
            (new_socket, "socket.__new__"), (connects_db, "sqlite3.connect"), (imports, "import"),
            (browser, "webbrowser.open"), (kills, "os.kill os.killpg"),
            (starts, "subprocess.Popen os.system os.exec os.spawn os.posix_spawn os.startfile os.startfile/2 os.fork os.forkpty "
                     "pty.spawn _winapi.CreateProcess _winapi.TerminateProcess _winapi.OpenProcess ensurepip.bootstrap"),
            (inside, "gc.get_objects gc.get_referrers gc.get_referents sys._current_frames sys._current_exceptions "
                     "sys.setprofile sys.remote_exec"), (debugs, "pdb.Pdb sys.settrace"),
            (runs, "marshal.loads code.__new__ function.__new__"), (compiles, "compile"), (executes, "exec"),
            (code_set, "object.__setattr__"), (frames, "object.__getattr__ sys._getframe"), (unpickles, "pickle.find_class"),
            (asks_windows, "_wmi.exec_query"), (monitors, "sys.monitoring.register_callback"),
            (registry, "winreg.OpenKey winreg.QueryValue winreg.ConnectRegistry")):
        table.update(dict.fromkeys(events.split(), do))

    def plain(x):
        """What the program may have made, as something that runs no code of the program when it is looked at."""
        k = type(x)
        return x if x is None or k is str or k is int or k is bytes or k is code_type else \
            str.__getitem__(x, slice(None)) if issubclass(k, str) else int.__int__(x) if issubclass(k, int) else \
            bytes.__getitem__(x, slice(None)) if issubclass(k, bytes) else \
            tuple([plain(y) for y in tuple.__iter__(x)]) if issubclass(k, tuple) else ...

    def decide(event: str, args: tuple) -> tuple:
        """(None, None): let it happen. Otherwise the error to raise, or why it is refused."""
        try:
            do = table.get(event, 0)
            if do is None:
                return None, None
            if do != 0:
                do(event, tuple([plain(x) for x in args]) if do is not monitors else args)
                if do is binds or do is sends:
                    network_of(event, args[0], plain(args[1]))
            elif event.startswith("ctypes."):
                native(event, tuple([plain(x) for x in args]))
            elif event.startswith(PYTHON):
                refuse(event, args)
            return None, None
        except Denied as ex:
            return None, str(ex)
        except BaseException as ex:
            return BaseException.with_traceback(ex, None), None

    if os.name == "nt":
        near_only(text_of)
    quiet_signals()
    if "_socket" in sys.modules:
        _socket_()
    if "_overlapped" in sys.modules:
        patched.append(1)
        overlapped(sys.modules["_overlapped"])
    if "sqlite3" in sys.modules:             # (the check has loaded it)
        watched.append(1)
        databases()
    for name in ("_tkinter", "tkinter", "winsound", "_interpreters", "concurrent.interpreters", "concurrent.futures.interpreter"):
        sys.modules.pop(name, None)
    if "torch" in sys.modules and hasattr(sys.modules["torch"], "_C"):
        torch_files(sys.modules["torch"]._C)
    import _imp
    create = _imp.create_builtin

    def create_builtin(spec):
        if str(spec.name) in BARRED or spec.name in ("_signal", "nt", "posix", "_imp", "_thread", "atexit"):
            raise ImportError(f"capability denied: the program may not use `{spec.name}`")
        return create(spec)
    _imp.create_builtin = closed(create_builtin)
    if os.name != "nt":
        try:
            import _posixsubprocess          # (it has no audit event)
            _posixsubprocess.fork_exec = closed(lambda *args, **kw: starts("_posixsubprocess.fork_exec", args))
            import multiprocessing.context   # (from 3.14 the default is forkserver, whose locks start a process to clean up after
            multiprocessing.context._default_context.set_start_method("fork", force=True)    # them: a ThreadPool's lock)
            if sys.platform == "darwin":
                import fcntl  # noqa: F401
        except ImportError:
            pass
        import posix
        for name in ("open", "unlink", "remove", "rmdir", "rename", "replace", "link", "symlink", "mkdir", "mkfifo", "mknod", "chmod",
                     "chown", "utime"):
            f = getattr(posix, name, None)
            if f in os.supports_dir_fd:
                g = from_folder(f)
                os.supports_dir_fd.add(g)
                setattr(posix, name, g)
                setattr(sys.modules["os"], name, g)
        make_temp()
    if os.name != "nt" or sys.modules.keys() & {"numpy", "torch"}:
        wall()
    else:                                    # (it takes longer than many a program)
        from _thread import start_new_thread

        def soon():
            sleep(0.2)
            try:
                wall()
            finally:
                waits.clear()
        waits.append(1)
        start_new_thread(soon, ())
    veiled()
    if "tqdm.std" in sys.modules:
        no_bars(sys.modules["tqdm.std"].tqdm)
    for name in NATIVE_FILES:
        if name in sys.modules:
            native_files(sys.modules[name])
    sys.meta_path.insert(0, later)

    def hook(event, args, quiet=None, inner=None, denied=None):
        if event not in quiet:
            ex, why = inner(event, args)
            if why is not None:
                raise denied(why)
            if ex is not None:
                raise ex
    sys.addaudithook(type(hook)(hook.__code__, {"__builtins__": {}}, "hook", (
        frozenset(k for k, v in table.items() if v is None), hidden_in(decide), public)))
    return hidden_in(leaves)


def far(p: str) -> bool:
    """Does this path lead to another machine? Windows goes there, with the user's name and password, as soon as it looks."""
    return os.name == "nt" and p[:2] in ("\\\\", "//", "\\/", "/\\") and not (p[2:4] in ("?\\", ".\\", "?/", "./") and p[5:6] == ":")


def near_only(text_of) -> None:
    """Windows: `os.stat` and the like, for which there is no audit event, look at this machine only."""
    import nt
    import ntpath

    def checked(f):
        def look(path, *args, **kw):
            kind = type(path)
            if kind is not str and kind is not int:
                path = os.fspath(path) if not issubclass(kind, int) else int(path)
                if type(path) is not int:
                    path = text_of(path) if issubclass(type(path), str) else path
            if type(path) is str and path[:1] in ("\\", "/") and far(path) or type(path) is bytes and far(os.fsdecode(path)):
                raise Denied(f"capability denied: {path!r} is on the network")
            return f(path, *args, **kw)
        return closed(look, f.__name__)

    for name in ("stat", "lstat", "access", "readlink", "statvfs", "_path_exists", "_path_lexists", "_path_isfile", "_path_isdir",
                 "_path_islink", "_path_isjunction", "_path_isdevdrive", "_getfinalpathname", "_getdiskusage", "_getvolumepathname",
                 "_findfirstfile"):
        f = getattr(nt, name, None)
        if f is not None:
            g = checked(f)
            for m in (nt, ntpath, sys.modules.get("genericpath"), sys.modules["os"]):
                for k, v in list(vars(m).items()) if m else ():
                    if v is f:
                        setattr(m, k, g)


def quiet_signals() -> None:
    """The handler of a signal runs in the middle of anything: it is not told of what."""
    import _signal

    def keep(real):
        out = None
        while True:
            number, handler = yield out
            if callable(handler) and type(handler) is not type(len):
                handler = alone(handler)
            try:
                out = real(number, handler), None
            except Exception as ex:
                out = None, ex

    def alone(handler):
        return closed(lambda number, frame: handler(number, None))

    ask = keep(_signal.signal)
    next(ask)

    def signal(signalnum, handler, /, send=ask.send):
        out, ex = send((signalnum, handler))
        if ex is not None:
            raise ex
        return out
    _signal.signal = closed(signal)
