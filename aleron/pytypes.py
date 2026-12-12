"""Mistakes of type in a Python program, found without running it.

The program is followed the way it will run, with kinds of values in place of values: the statements in order, both
branches of an `if`, the body of a loop until nothing new comes out, the body of a function for each kind of argument
it is called with. Only what must fail is reported: where one of the kinds a value may have is unknown, or fits,
nothing is said. Python itself says what fits: `"a" + 1` is tried on sample values, `"a".foo` by looking at `str`.

    find(tree) -> [Diag]         E0101 a missing attribute or a variable without a value, E0201 a wrong kind of value,
                                 E0202 wrong arguments, E0301 an index past the end of a tuple
"""
from __future__ import annotations

import ast
import builtins
import collections
import contextlib
import functools
import io
import importlib
import importlib.util
import operator
import re
import sys
import time
import types

from . import trees
from .diagnostics import Diag

LONG = re.compile(r"\d{4}")      # a width that would make a long text
LIMIT = 1.5              # seconds; a program that takes longer to follow is not checked this way


class Stop(Exception):
    """The program takes too long to follow."""


class Again(BaseException):
    """This function calls itself: what it gives is worked out from the start, see `rounds`."""
    def __init__(self, key):
        self.key = key


class Bottom(BaseException):
    """A call of a function that is being followed, of which nothing is known yet: what comes after it is for the next round.
    Or what cannot work, in a loop that is only looked at: what comes after it would be guessed from a guess."""


# ---------------------------------------------------------------- kinds of values
class Any_:
    def __repr__(self):
        return "unknown"


ANY = Any_()


class P:
    """int, float, str, bool, None, bytes, complex; `val` when the program says which one."""
    __slots__ = ("name", "val", "of")

    def __init__(self, name, val=..., of=None):
        self.name, self.val = name, val
        self.of = of            # (s, v, k): this int is k more than the length that `s` had at its version v


INT, FLOAT, STR, BOOL, NONE, BYTES = P("int"), P("float"), P("str"), P("bool"), P("None"), P("bytes")
SAMPLES = {"int": 1, "float": 1.5, "str": "a", "bool": True, "None": None, "bytes": b"a", "complex": 1j}


class Seq:
    """A list, set, deque, iterator, ... that may change: `elem` is the kind of its items, None until it has any."""
    def __init__(self, kind, elem=None):
        self.kind, self.elem = kind, elem
        self.size = None            # how many items, when the program says so
        self.items = None           # the items themselves, when they are written out and nothing changes them
        self.version = 0            # counts what may change the number of items


class Map:
    def __init__(self, kind, key=None, val=None):
        self.kind, self.key, self.val = kind, key, val
        self.at: dict = {}           # the kinds of what is under the keys that the program writes out
        self.rest = val              # ... and under the others
        self.default = None
        self.home = None             # of `{}`: the function that wrote it


class Tup:
    def __init__(self, items):
        self.items = tuple(items)


class Cls:
    """A class of the program."""
    def __init__(self, name, bases, opaque):
        self.name, self.bases, self.opaque = name, bases, opaque
        self.attrs: dict = {}        # what the class body defines
        self.held: dict = {}         # what its objects hold
        self.fields = None           # of a dataclass: [(name, has a default)]
        self.enum = self.error = self.mixed = False     # mixed: an enum whose members are also str or int
        self.created = False         # does the program make an object of it?
        self.defaults: dict = {}     # of a dataclass: what a field holds that is not given
        self.frozen = False          # a dataclass whose objects do not change
        self.tup = None              # of a namedtuple: the names of its items

    def mro(self):
        out = [self]
        for b in self.bases:
            if isinstance(b, Cls):
                out += [c for c in b.mro() if c not in out]
        return out

    def vague(self) -> bool:
        return any(c.opaque for c in self.mro())

    def find(self, name):
        for c in self.mro():
            if name in c.attrs:
                return c.attrs[name]
        return None


class Inst:
    def __init__(self, cls):
        self.cls = cls


class Func:
    settable = abstract = hashes = False

    def __init__(self, node, scope, name, cls=None):
        self.node, self.scope, self.name, self.cls = node, scope, name, cls
        self.me = None               # the object it is a method of
        self.how = None              # "static", "class", "property"
        self.defaults: dict = {}

    def bind(self, me):
        f = Func(self.node, self.scope, self.name, self.cls)
        f.me, f.how, f.defaults = me, self.how, self.defaults
        f.settable, f.abstract, f.hashes = self.settable, self.abstract, self.hashes
        return f


class Bound:
    """A method of a builtin value: `xs.append`."""
    def __init__(self, obj, name):
        self.obj, self.name = obj, name


class Ext:
    """Something of Python's own: a builtin, a function or a class of the standard library."""
    def __init__(self, obj):
        self.obj = obj


class Mod:
    def __init__(self, mod):
        self.mod = mod


class XI:
    """An object of a class of the standard library."""
    def __init__(self, cls):
        self.cls = cls


class Sup:
    def __init__(self, cls, me):
        self.cls, self.me = cls, me


class Un:
    """One of several kinds."""
    def __init__(self, items):
        self.items = tuple(items)


PY = {"list": list, "set": set, "frozenset": frozenset, "deque": collections.deque, "tuple": tuple, "range": range,
      "iter": type(iter([])), "view": type({}.keys()), "dict": dict, "Counter": collections.Counter, "OrderedDict": collections.OrderedDict,
      "defaultdict": collections.defaultdict}
GENERATOR = type(x for x in ())
EMPTY = {"list": [], "set": set(), "frozenset": frozenset(), "deque": collections.deque(), "tuple": (), "range": range(1),
         "view": {}.keys(), "dict": {}, "Counter": collections.Counter(), "OrderedDict": collections.OrderedDict(),
         "defaultdict": collections.defaultdict(int)}


def members(t):
    return t.items if isinstance(t, Un) else (t,)


def same(a, b) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, P):
        return a.name == b.name
    if isinstance(a, Inst):
        return a.cls is b.cls
    if hasattr(a, "sig"):
        return a.sig() == b.sig()
    if isinstance(a, (Ext, XI)):
        return a.__dict__ == b.__dict__
    if isinstance(a, Tup):
        return len(a.items) == len(b.items) and all(same(x, y) for x, y in zip(a.items, b.items))
    if isinstance(a, Func):
        return a.node is b.node and a.scope is b.scope and a.me is b.me
    return False


def show(t, depth=0) -> str:
    if t is None or t is ANY or depth > 2:
        return "?"
    if isinstance(t, P):
        return t.name
    if isinstance(t, Seq):
        kind = {"iter": "iterator"}.get(t.kind, t.kind)
        return kind if t.elem is None or t.elem is ANY or kind == "range" else f"{kind}[{show(t.elem, depth + 1)}]"
    if isinstance(t, Map):
        return t.kind if t.key in (None, ANY) else f"{t.kind}[{show(t.key, depth + 1)}, {show(t.val, depth + 1)}]"
    if isinstance(t, Tup):
        return "tuple[" + ", ".join(show(x, depth + 1) for x in t.items) + "]"
    if isinstance(t, Inst):
        return t.cls.name
    if isinstance(t, XI):
        return t.cls.__name__
    if isinstance(t, Un):
        return " | ".join(dict.fromkeys(show(x, depth + 1) for x in t.items))
    if isinstance(t, Cls):
        return f"the class {t.name}"
    if isinstance(t, (Func, Bound)):
        return f"the function {t.name}"
    if isinstance(t, Mod):
        return f"the module {t.mod.__name__}"
    if isinstance(t, Ext):
        return f"`{getattr(t.obj, '__name__', t.obj)}`"
    return "?"


class NoSample(Exception):
    pass


XSAMPLE_PATH = __import__("pathlib").Path


class Wrong(Exception):
    """This cannot work: what would be reported."""
    def __init__(self, code, msg, fix=None):
        self.code, self.msg, self.fix = code, msg, fix


def sample(t):
    """A value of this kind."""
    if isinstance(t, P):
        if t.val is ... or isinstance(t.val, int) and abs(t.val) > 10000 or isinstance(t.val, (str, bytes)) and len(t.val) > 2000:
            return SAMPLES[t.name]
        return t.val
    if isinstance(t, Tup):
        return tuple(sample(x) for x in t.items)
    if isinstance(t, Seq) and t.kind in ("list", "tuple", "set", "deque") and t.elem is not None:
        return EMPTY[t.kind].__class__([sample(t.elem)])
    if isinstance(t, XI) and t.cls in XSAMPLE:
        return XSAMPLE[t.cls]
    raise NoSample


def loose(t):
    """A value that says only which type it is of: an empty list for any list."""
    if isinstance(t, (Seq, Map)) and t.kind in EMPTY:
        return EMPTY[t.kind]
    if isinstance(t, Seq) and t.kind == "iter":
        return iter(())
    if isinstance(t, Tup):
        return ()
    return sample(t)


class Anything:
    """Fits every `{...}` of a format."""
    def __getattr__(self, name):
        return self

    def __getitem__(self, k):
        return self

    def __format__(self, spec):
        return ""


def file_class(mode):
    """The kind of the file that open() gives with this mode."""
    if not isinstance(mode, str) or "+" in mode:
        return io.TextIOWrapper if isinstance(mode, str) and "b" not in mode else None
    if "b" in mode:
        return io.BufferedReader if "r" in mode else io.BufferedWriter
    return TEXT_FILE[any(k in mode for k in "wax")]


class Frame:
    """The variables of the module or of one call."""
    def __init__(self, parent, kind, local=frozenset(), out=frozenset()):
        self.parent, self.kind, self.local, self.out = parent, kind, local, out
        self.vars: dict = {}
        self.all: dict = {}           # every kind a variable ever had
        self.alive = True
        self.returns = None
        self.yields = None
        self.breaks: list = []
        self.continues: list = []
        self.globals: set = set()
        self.cls = None
        self.me = None
        self.maybe: set = set()
        self.node = None              # of a call: the function
        self.lost = False             # this call does not come here, as far as is known: what is found says little
        self.alone = False            # of a call: no function inside it can read its variables


BUILTIN_EXC = {n for n in dir(builtins) if isinstance(getattr(builtins, n), type) and issubclass(getattr(builtins, n), BaseException)}
CATCHES = {"Exception", "BaseException", "TypeError", "AttributeError", "NameError", "LookupError", "UnboundLocalError", "FrozenInstanceError"}
OPS = {ast.Add: ("+", operator.add), ast.Sub: ("-", operator.sub), ast.Mult: ("*", operator.mul),
       ast.Div: ("/", operator.truediv), ast.FloorDiv: ("//", operator.floordiv), ast.Mod: ("%", operator.mod),
       ast.Pow: ("**", operator.pow), ast.BitAnd: ("&", operator.and_), ast.BitOr: ("|", operator.or_),
       ast.BitXor: ("^", operator.xor), ast.LShift: ("<<", operator.lshift), ast.RShift: (">>", operator.rshift),
       ast.MatMult: ("@", operator.matmul)}
DUNDER = {"+": "add", "-": "sub", "*": "mul", "/": "truediv", "//": "floordiv", "%": "mod", "**": "pow", "&": "and",
          "|": "or", "^": "xor", "<<": "lshift", ">>": "rshift", "@": "matmul"}
CMPS = {ast.Lt: ("<", operator.lt, "lt", "gt"), ast.LtE: ("<=", operator.le, "le", "ge"),
        ast.Gt: (">", operator.gt, "gt", "lt"), ast.GtE: (">=", operator.ge, "ge", "le")}
# methods that always give the same kind, whatever their arguments are
STR_GIVES = {**dict.fromkeys("upper lower strip lstrip rstrip replace join format title capitalize swapcase center ljust rjust "
                             "zfill translate casefold expandtabs removeprefix removesuffix format_map".split(), STR),
             **dict.fromkeys("find rfind index rindex count".split(), INT),
             **dict.fromkeys("startswith endswith isdigit isalpha isalnum isspace isupper islower isnumeric isdecimal "
                             "isidentifier istitle isprintable isascii".split(), BOOL), "encode": BYTES}
METHOD_ARGS = {"list": {"append": (1, 1), "extend": (1, 1), "insert": (2, 2), "pop": (0, 1), "remove": (1, 1), "index": (1, 3),
                        "count": (1, 1), "reverse": (0, 0), "clear": (0, 0), "copy": (0, 0)},
               "deque": {"append": (1, 1), "appendleft": (1, 1), "extend": (1, 1), "extendleft": (1, 1), "pop": (0, 0),
                         "popleft": (0, 0), "rotate": (0, 1), "clear": (0, 0), "remove": (1, 1), "count": (1, 1),
                         "insert": (2, 2), "copy": (0, 0), "reverse": (0, 0)},
               "set": {"add": (1, 1), "remove": (1, 1), "discard": (1, 1), "pop": (0, 0), "clear": (0, 0), "copy": (0, 0),
                       "issubset": (1, 1), "issuperset": (1, 1), "isdisjoint": (1, 1), "symmetric_difference": (1, 1)},
               "dict": {"get": (1, 2), "items": (0, 0), "keys": (0, 0), "values": (0, 0), "setdefault": (1, 2),
                        "pop": (1, 2), "popitem": (0, 1), "clear": (0, 0), "copy": (0, 0), "update": (0, 1),
                        "most_common": (0, 1), "move_to_end": (1, 2)}}
METHOD_ARGS["Pattern"] = {"match": (1, 3), "search": (1, 3), "fullmatch": (1, 3), "findall": (1, 3), "finditer": (1, 3), "sub": (2, 3),
                          "split": (1, 2)}
for _k in ("OrderedDict", "Counter", "defaultdict"):
    METHOD_ARGS[_k] = METHOD_ARGS["dict"]
# what functions of the standard library give, and the kinds of their arguments (s: text or a path, n: a number)
LIB = {"time.time": "float", "time.perf_counter": "float", "time.monotonic": "float", "time.sleep": "None n",
       "time.strftime": "str s", "random.randint": "int nn", "random.randrange": "int", "random.random": "float",
       "random.uniform": "float nn", "random.gauss": "float nn", "random.shuffle": "None", "json.dumps": "str", "json.loads": "? s",
       "path.join": "str ssssss", "path.basename": "str s", "path.dirname": "str s", "path.exists": "bool", "path.isfile": "bool",
       "path.isdir": "bool", "path.getsize": "int", "path.abspath": "str s", "os.getcwd": "str", "os.listdir": "list",
       "os.makedirs": "None", "os.mkdir": "None", "re.sub": "str s.s", "re.split": "list? ss", "re.match": "match ss",
       "re.prefixmatch": "match ss", "re.search": "match ss", "re.fullmatch": "match ss", "re.escape": "str s", "textwrap.fill": "str s", "textwrap.wrap": "list s",
       "textwrap.dedent": "str s", "secrets.token_hex": "str", "heapq.heapify": "None", "math.prod": "?"}
PLACES = {"ntpath": "path", "posixpath": "path", "genericpath": "path", "nt": "os", "posix": "os", "_json": "json", "_bisect": "bisect"}
# modules that do not hold the same on every system, and names that only some have
SYSTEM = {"os", "select", "signal", "socket", "sys", "time", "errno", "stat", "locale", "ssl", "multiprocessing", "asyncio", "mmap"}
SOME = re.compile(r"[A-Z_]+$|.*(uid|gid|pgrp|sid|fork|wait|exec|spawn|sched|posix|chown|chroot|xattr|pty|startfile|uname|nice|mkfifo)")
XSAMPLE: dict = {}       # an object of some classes of the standard library
RESULTS: dict = {}       # functions of the standard library -> the class of what they give
WITH: dict = {}          # what objects of a class have besides what the class has
TEXT_FILE = type("TextIOWrapper", (io.TextIOWrapper,), {}), type("TextIOWrapper", (io.TextIOWrapper,), {})       # to read, to write
CORO = types.CoroutineType
NEEDS_BYTES = {"base64.b64encode", "base64.urlsafe_b64encode", "base64.b32encode", "base64.b16encode", "zlib.compress", "zlib.crc32",
               "gzip.compress", "hmac.new"}
# names of these modules that only some systems have: nothing else is missing
EXACT = {"sys": re.compile(r"_|pypy|get|set|ps\d|last_|tracebacklimit|exitfunc|win|dll|abi|real_|monitoring|activate|deactivate|is_"),
         "time": re.compile(r"_|clock_|CLOCK_|pthread|tzset"),
         "asyncio": re.compile(r"_|.*(Selector|Proactor|Watcher|Policy|policy|unix|windows|graph|stack|Task|Event|Exc|Shut|timeout)")}
KEYWORDS = {"json.dumps": "skipkeys ensure_ascii check_circular allow_nan cls indent separators default sort_keys obj",
            "concurrent.futures.thread.ThreadPoolExecutor": "max_workers thread_name_prefix initializer initargs",
            "collections.deque": "iterable maxlen", "itertools.product": "repeat", "builtins.print": "sep end file flush",
            "builtins.sorted": "key reverse", "builtins.open": "file mode buffering encoding errors newline closefd opener"}
CHECKED = ()             # classes of the standard library whose objects have no attributes of their own: see classes()
PURE_MODULES = {"math"}
CONTAINERS = (Seq, Map)


def classes(tree) -> tuple:
    """Those of the modules that the program imports (importing a module takes its time)."""
    used = {m.split(".")[0] for n in trees.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
            for m in ([n.module or ""] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names])}
    for d in (XSAMPLE, RESULTS, WITH):
        d.clear()
    out: list = [re.Match, re.Pattern, io.TextIOWrapper, io.StringIO, *TEXT_FILE, io.BytesIO, io.BufferedReader, io.BufferedWriter, CORO]
    for c in out[2:9]:
        WITH[c] = {"mode", "name"}
    if "datetime" in used:
        import datetime
        XSAMPLE.update({datetime.date: datetime.date(2024, 1, 1), datetime.datetime: datetime.datetime(2024, 1, 1),
                        datetime.timedelta: datetime.timedelta(1), datetime.time: datetime.time(1)})
    if "decimal" in used:
        import decimal
        XSAMPLE[decimal.Decimal] = decimal.Decimal("1.5")
    if "fractions" in used:
        import fractions
        XSAMPLE[fractions.Fraction] = fractions.Fraction(1, 2)
    if "pathlib" in used:
        import pathlib
        XSAMPLE[pathlib.Path] = pathlib.Path("a")
    if "csv" in used:
        import csv
        RESULTS[csv.writer] = type(csv.writer(io.StringIO()))
        WITH[csv.DictWriter] = {"fieldnames", "restval", "extrasaction", "writer"}
        out += [csv.DictReader, csv.DictWriter, RESULTS[csv.writer]]
    if "concurrent" in used:
        import concurrent.futures as cf
        RESULTS[cf.ThreadPoolExecutor, "submit"] = RESULTS[cf.ProcessPoolExecutor, "submit"] = cf.Future
        for c in (cf.ThreadPoolExecutor, cf.ProcessPoolExecutor, cf.Future):
            WITH[c] = {"_max_workers"}
            out.append(c)
    if "logging" in used:
        import logging
        RESULTS[logging.getLogger] = logging.Logger
        WITH[logging.Logger] = set(vars(logging.getLogger()))
        out.append(logging.Logger)
    if "sqlite3" in used:
        import sqlite3
        c, k = sqlite3.Connection, sqlite3.Cursor
        RESULTS.update({sqlite3.connect: c, **{(a, n): k for a in (c, k) for n in ("execute", "executemany", "executescript")}, (c, "cursor"): k})
        out += [c, k]
    if "uuid" in used:
        import uuid
        RESULTS.update(dict.fromkeys((uuid.uuid1, uuid.uuid3, uuid.uuid4, uuid.uuid5), uuid.UUID))
        XSAMPLE[uuid.UUID] = uuid.UUID(int=0)
    if "random" in used:
        import random
        out.append(random.Random)
    if "hashlib" in used:
        import hashlib
        for n in ("sha256", "md5", "sha1", "sha512"):
            f = getattr(hashlib, n)
            RESULTS[f] = type(f())
            out.append(type(f()))
    if "queue" in used:
        import queue
        for c in (queue.Queue, queue.PriorityQueue, queue.LifoQueue):
            WITH[c] = set(vars(c()))
            out.append(c)
    if "threading" in used:
        import threading
        out.append(threading.Thread)
        WITH[threading.Thread] = set(vars(threading.Thread()))
    return (*XSAMPLE, *out)


# modules whose functions change nothing that they are given
READS = {"statistics", "itertools", "json", "math", "textwrap", "string", "re", "csv", "pprint", "fractions", "decimal", "datetime"}


def flat(t) -> bool:
    return isinstance(t.elem if isinstance(t, Seq) else t.val, (P, type(None)))


def written(k) -> bool:
    return isinstance(k, P) and isinstance(k.val, (str, int))


def only_read(tree) -> set:
    """The texts that this program has only as keys it reads: d["x"], with no "x" anywhere else."""
    added = {id(n.target) for n in trees.walk(tree) if isinstance(n, ast.AugAssign)}
    keys = [n.slice for n in trees.walk(tree) if isinstance(n, ast.Subscript) and (isinstance(n.ctx, ast.Load) or id(n) in added)]
    read = {id(k): k.value for k in keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    other = {w for n in trees.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in read
             for w in (n.value, *n.value.replace(",", " ").split())}
    return set(read.values()) - other - {k.arg for n in trees.walk(tree) if isinstance(n, ast.Call) for k in n.keywords}


def find(tree, files=(), implicit=False) -> list:
    """What must fail in this program, as far as it is followed in that time. `files`: the modules beside it;
    `implicit`: the last line of a function is what it gives, as Aleron has it."""
    from . import pytensors
    torch = pytensors.uses(tree) and pytensors.ready()
    w = Walker(tree, files)
    w.implicit = implicit
    if torch:
        w.torch = pytensors.Torch(w)
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 8000))
    try:
        w.run()
    except (Stop, RecursionError):
        pass
    finally:
        sys.setrecursionlimit(old)
    return sorted(w.out, key=lambda d: (d.line, d.col))


# modules whose package is called otherwise
PYPI = {"cv2": "opencv-python", "PIL": "pillow", "sklearn": "scikit-learn", "yaml": "pyyaml", "skimage": "scikit-image",
        "bs4": "beautifulsoup4", "dateutil": "python-dateutil", "dotenv": "python-dotenv", "jwt": "pyjwt", "attr": "attrs",
        "Crypto": "pycryptodome", "serial": "pyserial", "usb": "pyusb", "magic": "python-magic", "docx": "python-docx",
        "pptx": "python-pptx", "fitz": "pymupdf", "google.protobuf": "protobuf", "gi": "pygobject", "OpenGL": "pyopengl"}

# the parts of PyTorch whose names are the same everywhere
ENUMS = ("Enum", "IntEnum", "StrEnum", "Flag", "IntFlag")
TORCH = {"torch", "torch.nn", "torch.nn.functional", "torch.optim", "torch.utils.data", "torch.optim.lr_scheduler", "aleron.torchlib"}


class Walker:
    implicit = False
    plain_texts = None                # see texts()
    torch = None                      # see pytensors.py

    def __init__(self, tree, files=()):
        self.tree, self.files = tree, set(files)
        self.out: list = []
        self.told: set = set()
        self.slices = any(isinstance(n, ast.Name) and n.id == "slice" for n in trees.walk(tree))
        self.missed = 0               # what `unheard` kept back
        self.quiet = 0                # 1: a first look, nothing is reported
        self.start = time.perf_counter()
        self.steps = 0
        self.made: dict = {}          # the containers made at each place of the program
        self.memo: dict = {}
        self.gone = False
        self.sure = None              # the first time through a loop: this is certain to run (see can())
        self.only_read = only_read(tree)
        nodes = list(trees.walk(tree))
        self.paths = any(isinstance(n, ast.Attribute) and n.attr == "path" and isinstance(n.value, ast.Name) and n.value.id == "sys"
                         for n in nodes)             # it changes where modules are looked for
        self.trying = 0              # how many `try`s with an `except` this is inside
        self.epoch = 0                # how often what a container, an object or a variable holds became wider
        self.active: dict = {}
        self.rounds_of = None         # see `rounds`: the function that calls itself
        self.gives: dict = {}         # what the functions gave that it calls, so far
        self.passes = 0               # how many of the ways in which it is quiet are loops that are only looked at
        self.looking = False          # is that still to be found out?
        self.moved = False
        self.depth = 0
        self.seen: set = set()        # functions that were followed and reported on
        self.funcs: list = []
        self.classes: list = []
        # what the program asks for before it uses it: hasattr(x, "name")
        self.asked = {n.args[1].value for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in (
            "hasattr", "getattr", "setattr") and len(n.args) > 1 and isinstance(n.args[1], ast.Constant)}
        self.stored = {n.attr for n in nodes if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load)}
        # self.x = ...: in which classes, if nothing else gives `x` a value
        own: dict = {}
        self.stored_by: dict = {}
        for c in nodes:
            if isinstance(c, ast.ClassDef):
                for d in c.body:
                    if isinstance(d, ast.FunctionDef) and d.args.args:
                        for n in trees.walk(d):
                            if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name) and (
                                    n.value.id == d.args.args[0].arg):
                                own[id(n)] = c.name
        for n in nodes:
            if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load):
                self.stored_by.setdefault(n.attr, set()).add(own.get(id(n)))
        self.dynamic = any(isinstance(n, ast.Name) and n.id in ("exec", "eval", "globals", "locals", "__import__")
                           or isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "vars" and not n.args
                           for n in nodes)
        # objects may have other attributes than those that are written out, and other values in these
        self.unlike = any(isinstance(n, ast.Name) and n.id in ("setattr", "delattr") or isinstance(n, ast.FunctionDef) and n.name in (
            "__getattr__", "__getattribute__", "__setattr__") for n in nodes)
        self.loose_held = self.unlike or any(isinstance(n, ast.Attribute) and n.attr == "__dict__" or isinstance(n, ast.Name) and n.id == "vars"
                                             for n in nodes)
        self.plain_add = not any(isinstance(n, ast.FunctionDef) and re.fullmatch("__r?(add|sub|truediv|floordiv|pow)__", n.name) or
                                 isinstance(n, (ast.Import, ast.ImportFrom)) and any(
                                     x.split(".")[0] not in sys.stdlib_module_names
                                     for x in ([n.module or "?"] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names]))
                                 for n in nodes)
        self.stdlib = not any(isinstance(n, (ast.Import, ast.ImportFrom)) and any(
            x.split(".")[0] not in sys.stdlib_module_names
            for x in ([n.module or "?"] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names])) for n in nodes)
        self.named = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | self.stored
        self.type_names = {x.id: trees.text(n.value.args[0]) for n in nodes if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and
                           isinstance(n.value.func, ast.Name) and n.value.func.id == "type" and len(n.value.args) == 1
                           for x in n.targets if isinstance(x, ast.Name)}        # t = type(x)
        self.global_names = {x for n in nodes if isinstance(n, (ast.Global, ast.Nonlocal)) for x in n.names}
        self.late = {n.name for n in nodes if isinstance(n, ast.ExceptHandler) and n.name} | {
            x.id for n in nodes if isinstance(n, ast.Delete) for x in n.targets if isinstance(x, ast.Name)}
        self.locals_of: dict = {}
        self.mod = Frame(None, "module", self.names_in(tree))
        self.f = self.mod
        global CHECKED
        CHECKED = classes(tree)

    # ---- running
    def run(self) -> None:
        if self.dynamic or any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in trees.walk(self.tree)):
            return
        self.only_added()
        self.block(self.tree.body)
        self.f = self.mod
        self.mod.alive = True
        left = [f for f in self.funcs if id(f.node) not in self.seen]
        for loud in (False, True):          # what nothing calls, with arguments of unknown kinds
            self.quiet = int(not loud)
            for f in left:
                if isinstance(f.me, Inst) and not f.me.cls.created:
                    f = f.bind(ANY)
                args = f.node.args
                n = len(args.posonlyargs) + len(args.args)
                try:
                    self.call_func(f, [ANY] * (n if f.me is None else n - 1), {}, f.node, free=True)
                except Wrong:
                    pass

    def only_added(self) -> None:
        """`n += 1` where nothing else gives `n` a value."""
        for scope in [self.tree, *(n for n in trees.walk(self.tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))]:
            args = getattr(scope, "args", None)
            given = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a} if args else set()
            added, todo = {}, list(scope.body)
            while todo:
                n = todo.pop()
                if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                    if n.target.id not in added or n.lineno < added[n.target.id].lineno:
                        added[n.target.id] = n
                    todo.append(n.value)
                    continue
                if isinstance(n, ast.Name):
                    if not isinstance(n.ctx, ast.Load):
                        given.add(n.id)
                    continue
                if isinstance(n, (
                        ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.ExceptHandler,
                        ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
                    given |= self.names_in(ast.Module([n], []))
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                todo += trees.children(n)
            for name, n in added.items():
                if name not in given and name not in self.global_names and not hasattr(builtins, name):
                    self.report("E0101", f"`{name}` has no value before this line adds to it", n, f"{name} = 0 before it")

    def tick(self) -> None:
        self.steps += 1
        if self.steps % 64 == 0 and time.perf_counter() - self.start > (LIMIT if self.torch is None else 10) or self.steps > 300_000:
            raise Stop

    def can(self) -> bool:
        """Is what is found now reported?"""
        return self.quiet == 0 or self.sure == self.quiet

    @contextlib.contextmanager
    def unsure(self):
        """What is in here may not run the first time through the loop."""
        kept, self.sure = self.sure, None
        try:
            yield
        finally:
            self.sure = kept

    @contextlib.contextmanager
    def unheard(self):
        """Nothing in here is reported."""
        kept, self.sure = self.sure, None
        self.quiet += 1
        try:
            yield
        finally:
            self.quiet -= 1
            self.sure = kept

    def report(self, code, msg, node, fix=None) -> None:
        if not self.can() or self.trying and code == "E0301" or any(msg.endswith(f"has no `{n}`") for n in self.asked):
            self.missed += 1
            return
        key = (node.lineno, node.col_offset, code)
        if key not in self.told:
            self.told.add(key)
            self.out.append(Diag(code, msg, node.lineno, node.col_offset + 1, fix=fix))

    def wrong(self, e: Wrong, node):
        self.report(e.code, e.msg, node, e.fix)
        if self.volume() == 0:
            raise Bottom
        return ANY

    def volume(self) -> int:
        """2: all that is found is reported; 1: not all that is found in loops; 0: nothing, in a loop that is gone through again."""
        return 2 if not self.quiet else 1 if self.sure == self.quiet else 0 if self.passes == self.quiet else -1

    # ---- kinds
    def join(self, a, b):
        if a is None or a is b:
            return b
        if b is None:
            return a
        if a is ANY or b is ANY:
            self.escape(a)
            self.escape(b)
            return ANY
        out = list(members(a))
        for x in members(b):
            for k, y in enumerate(out):
                if same(x, y):
                    if isinstance(x, P) and (x.of != y.of or not (x.val is y.val or type(x.val) is type(y.val) and x.val == y.val)):
                        out[k] = P(x.name)
                    elif isinstance(x, Tup) and x is not y:
                        out[k] = Tup(self.join(p, q) for p, q in zip(x.items, y.items))
                    break
                if isinstance(x, Tup) and isinstance(y, Tup) and len(x.items) == len(y.items):
                    out[k] = Tup(self.join(p, q) for p, q in zip(x.items, y.items))
                    break
            else:
                out.append(x)
        if len(out) > 6:
            for x in out:
                self.escape(x)
            return ANY
        return out[0] if len(out) == 1 else Un(out)

    def escape(self, t, depth=0) -> None:
        """Something this program does not see may change the container."""
        if depth > 6:
            return
        if isinstance(t, Seq) and t.kind in ("tuple", "frozenset", "range"):        # (only what it holds can change)
            self.escape(t.elem, depth + 1)
        elif isinstance(t, Seq):
            self.changed(t)
            if t.elem is not ANY:
                e, t.elem = t.elem, ANY
                self.epoch += 1
                self.escape(e, depth + 1)
        elif isinstance(t, Map):
            if t.key is not ANY or t.val is not ANY:
                k, v, t.key, t.val, t.at, t.rest = t.key, t.val, ANY, ANY, {}, ANY
                self.epoch += 1
                self.escape(k, depth + 1)
                self.escape(v, depth + 1)
        elif isinstance(t, (Tup, Un)):
            for x in t.items:
                self.escape(x, depth + 1)

    def loosen(self, t):
        """Without the exact value: what a container or an object holds may be another one next time."""
        if isinstance(t, P):
            return P(t.name) if t.val is not ... or t.of else t
        if isinstance(t, Tup):
            return Tup(self.loosen(x) for x in t.items)
        if isinstance(t, Un):
            return Un(self.loosen(x) for x in t.items)
        return t

    def wider(self, old, new):
        """The kind of what holds `old` after it also gets `new`."""
        new = self.loosen(new)
        out = self.join(old, new)
        if self.key(out) != self.key(old):
            self.epoch += 1
        return out

    def changed(self, t) -> None:
        for x in members(t):
            if isinstance(x, Seq):
                x.size, x.items, x.version = None, None, x.version + 1

    def put(self, t, elem) -> None:
        for x in members(t):
            if isinstance(x, Seq):
                x.elem = self.wider(x.elem, elem)

    def put_item(self, t, k, v) -> None:
        for x in members(t):
            if isinstance(x, Map):
                x.key, x.val = self.wider(x.key, k), self.wider(x.val, v)
                if x.key is ANY and x.val is ANY:
                    x.at, x.rest = {}, ANY
                elif written(k):
                    x.at[k.val] = self.wider(x.at.get(k.val), v)
                else:
                    x.rest = self.wider(x.rest, v)

    def put_all(self, t, m) -> None:
        """All that the dict `m` holds."""
        if m.key is None:
            return
        for k, v in list(m.at.items()):
            self.put_item(t, P(type(k).__name__, k), v)
        if m.rest is not None or not m.at:
            self.put_item(t, m.key, m.rest if m.rest is not None else m.val)

    def under(self, t, k):
        """What the dict `t` holds under the key `k`."""
        if t.val is None or t.val is ANY:
            return ANY
        if written(k) and k.val in t.at:
            return t.at[k.val] if t.rest is None else self.plain(self.join(t.at[k.val], t.rest))
        return self.plain(t.val)

    def plain(self, t):
        """One kind of value; values of several kinds, under a key that is not known, can be any."""
        return ANY if len({self.group(m) for m in members(t)} - {"None"}) > 1 else t

    def make(self, node, cls, kind, *what):
        """The container made at this place of the program: the same one every time."""
        key = (id(node), cls, kind)
        if key not in self.made:
            self.made[key] = cls(kind)
            self.epoch += 1
        t = self.made[key]
        if what and cls is Seq and what[0] is not None:
            self.put(t, what[0])
        elif what and cls is Map and what[0] is not None:
            self.put_item(t, *what)
        return t

    def key(self, t, depth=0):
        if t is None or t is ANY:
            return str(t)
        if isinstance(t, P):
            return t.name
        if isinstance(t, CONTAINERS):
            return id(t)
        if isinstance(t, Inst):
            return ("inst", id(t.cls))
        if isinstance(t, (Tup, Un)):
            if depth > 4:
                return "deep"
            ks = [self.key(x, depth + 1) for x in t.items]
            return (type(t).__name__, *(ks if isinstance(t, Tup) else sorted(ks, key=repr)))
        if isinstance(t, Func):
            return ("func", id(t.node), id(t.scope), self.key(t.me, depth + 1))
        if isinstance(t, Bound):
            return ("bound", self.key(t.obj, depth + 1), t.name)
        if hasattr(t, "sig"):
            return ("torch", t.sig())
        if isinstance(t, (Ext, XI)):
            return (type(t).__name__, id(t.obj if isinstance(t, Ext) else t.cls))
        return id(t)

    def type_of(self, v, node=None):
        """The kind of a real value that a sample gave."""
        if v is None:
            return NONE
        for py, t in ((bool, BOOL), (int, INT), (float, FLOAT), (str, STR), (bytes, BYTES), (complex, P("complex"))):
            if type(v) is py:
                return t
        if type(v) in XSAMPLE:
            return XI(type(v))
        if isinstance(v, XSAMPLE_PATH):
            return XI(next(c for c in XSAMPLE if issubclass(type(v), c)))
        if type(v) is tuple:
            return Tup(self.type_of(x, node) for x in v)
        if type(v) in (list, set, frozenset) and node is not None:
            elem = None
            for x in v:
                elem = self.join(elem, self.type_of(x, node))
            return self.make(node, Seq, type(v).__name__, elem)
        return ANY

    # ---- names
    def names_in(self, node) -> frozenset:
        """The names a function (or the module) gives a value."""
        out, todo = set(), list(trees.children(node))
        while todo:
            n = todo.pop()
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                out.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
                todo += n.decorator_list
                continue
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                out |= {(a.asname or a.name).split(".")[0] for a in n.names}
            elif isinstance(n, ast.ExceptHandler) and n.name:
                out.add(n.name)
            elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
                out.add(n.name)
            elif isinstance(n, ast.MatchMapping) and n.rest:
                out.add(n.rest)
            elif isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                out |= {x.target.id for x in trees.walk(n) if isinstance(x, ast.NamedExpr)}
                continue
            todo += trees.children(n)
        return frozenset(out)

    def load(self, name, node):
        f = self.f
        if name in f.vars:
            return f.vars[name]
        if name in f.local and name not in f.globals:
            if f.kind != "class" and name not in self.global_names and name not in f.maybe and name not in self.late \
                    and not hasattr(builtins, name):
                where = "" if f.kind == "module" else "in this function "
                return self.wrong(Wrong("E0101", f"`{name}` has no value yet {where}here",
                                        "give it a value before this line"), node)
            if f.kind != "class":
                return ANY
        f = f.parent if name not in f.globals else self.mod
        while f is not None:
            if f.kind != "class":
                if name in f.all:
                    return ANY if only_none(f.all[name]) else f.all[name]
                if name in f.local:
                    return ANY
            f = f.parent
        if hasattr(builtins, name):
            return Ext(getattr(builtins, name))
        return ANY

    def store(self, name, t) -> None:
        f = self.f
        if name in f.globals:
            f = self.mod
        elif name in f.out:
            p = f.parent
            while p is not None and (p.kind == "class" or name not in p.local):
                p = p.parent
            f = p or f
        if f is not self.f:
            t = self.loosen(t)
            f.vars[name] = self.join(f.vars.get(name), t)
        else:
            f.vars[name] = t
        old = f.all.get(name)
        if f.alone:                             # nothing else sees it
            f.all[name] = self.join(old, self.loosen(t)) if old is not None else t
            return
        f.all[name] = self.wider(old, t) if old is not None else t
        if old is None:
            self.epoch += 1

    # ---- statements
    def block(self, stmts) -> None:
        for k, s in enumerate(stmts):
            if not self.f.alive:
                return
            self.tick()
            m = getattr(self, "st_" + type(s).__name__, None)
            if m is not None:
                was = self.f.lost
                if self.quiet:
                    state = self.state(False)
                    try:
                        m(s)
                    except Bottom:
                        self.back(state)
                        self.f.alive = False
                else:
                    m(s)
                if self.f.lost and not was and stmts[k + 1:]:
                    with self.unheard():
                        self.block(stmts[k + 1:])
                    return

    def state(self, copy=True) -> tuple:
        f = self.f
        return (f, f.breaks, f.continues, f.lost, dict(f.vars) if copy else f.vars, self.quiet, self.sure, self.trying, self.depth,
                self.passes)

    def back(self, state) -> None:
        f, f.breaks, f.continues, f.lost, f.vars, self.quiet, self.sure, self.trying, self.depth, self.passes = state
        self.f = f

    def got(self, e):
        """What it gives; None: nothing is known of that yet."""
        if not self.quiet:
            return self.ev(e)
        state = self.state()
        try:
            return self.ev(e)
        except Bottom:
            self.back(state)
            return None

    def merge(self, envs) -> dict:
        out: dict = {}
        for env in envs:
            for k, t in env.items():
                out[k] = self.join(out[k], t) if k in out else t
        if len(envs) > 1:
            self.f.maybe |= {k for k in out if any(k not in e for e in envs)}
        return out

    def settle(self, envs) -> None:
        """The variables where several ways through the program meet again."""
        if envs:
            self.f.vars, self.f.alive = self.merge(envs), True
        else:
            self.f.alive = False

    def way(self, env, stmts, do=None) -> list:
        self.f.vars, self.f.alive = dict(env), True
        if do is not None:
            do()
        self.block(stmts)
        return [self.f.vars] if self.f.alive else []

    def st_Expr(self, s):
        self.gone = False
        t = self.ev(s.value)
        if isinstance(t, XI) and t.cls is CORO and isinstance(s.value, ast.Call):
            self.report("E0201", f"`{trees.text(s.value.func)}(...)` does nothing without `await`", s, f"await {trees.text(s.value)}"[:60])
        if self.gone and isinstance(s.value, ast.Call):      # sys.exit(), or a function that always ends with it
            self.f.alive = False
        self.gone = False

    def st_Assign(self, s):
        t = self.ev(s.value)
        for x in s.targets:
            self.assign(x, t, s.value)

    def st_AnnAssign(self, s):
        if s.value is not None:
            self.assign(s.target, self.ev(s.value), s.value)

    def st_AugAssign(self, s):
        old = self.ev(s.target, load=True)
        new = self.ev(s.value)
        if isinstance(s.op, ast.Add) and any(isinstance(x, Seq) and x.kind in ("list", "deque") for x in members(old)):
            elem = self.items_of(new, s.value)
            for x in members(old):
                if isinstance(x, Seq):
                    self.changed(x)
                    self.put(x, elem)
            if not isinstance(old, Un):
                return self.assign(s.target, old, s.value)
        t = self.binop(s.op, old, new, s, aug=True)
        for x in members(old):              # s |= {1}
            if isinstance(x, Seq) and x.kind in ("set", "deque"):
                self.put(x, self.peek(new))
                t = old
            elif isinstance(x, Map):
                for y in members(new):
                    if isinstance(y, Map):
                        self.put_all(x, y)
                    else:
                        self.escape(x)
                t = old
        self.assign(s.target, t, s.value)

    def peek(self, t):
        """The items of a container, without a complaint when it has none."""
        out = None
        for x in members(t):
            out = self.join(out, x.elem if isinstance(x, Seq) and x.elem is not None else
                            x.key if isinstance(x, Map) and x.key is not None else ANY)
        return out

    def st_Return(self, s):
        t = self.ev(s.value) if s.value is not None else NONE
        if t is not NONE and self.f.cls is not None and getattr(self.f.node, "name", "") == "__init__" and all(
                isinstance(m, (P, Seq, Map, Tup, Inst)) and not only_none(m) for m in members(t)):
            self.report("E0201", f"`__init__` gives nothing back, not {show(t)}", s)
        self.f.returns = self.join(self.f.returns, t)
        self.f.alive = False

    def st_Raise(self, s):
        if s.exc is not None:
            t = self.ev(s.exc)
            if isinstance(x := s.exc.func if isinstance(s.exc, ast.Call) else s.exc, ast.Name) and x.id == "NotImplemented":
                self.report("E0201", "`NotImplemented` is no exception", s, "raise NotImplementedError")
            for x in (t,) if not isinstance(t, Un) else ():
                if isinstance(x, (P, Seq, Map, Tup)):
                    self.report("E0201", f"`raise` needs an exception, got {show(x)}", s)
        self.f.alive = False

    def st_Pass(self, s):
        pass

    def st_Global(self, s):
        self.f.globals |= set(s.names)

    def st_Nonlocal(self, s):
        self.f.out = frozenset(self.f.out) | set(s.names)

    def st_Assert(self, s):
        self.ev(s.test)
        self.f.vars.update(self.narrow(s.test, True))

    def st_Delete(self, s):
        for x in s.targets:
            if isinstance(x, ast.Subscript):
                self.changed(self.ev(x.value))
            if isinstance(x, ast.Name):
                self.f.vars.pop(x.id, None)
            elif isinstance(x, ast.Subscript):
                self.ev(x.value)
                self.ev(x.slice)
            elif isinstance(x, ast.Attribute):
                self.ev(x.value)

    def st_Break(self, s):
        self.f.breaks.append(dict(self.f.vars))
        self.f.alive = False

    def st_Continue(self, s):
        self.f.continues.append(dict(self.f.vars))
        self.f.alive = False

    def st_If(self, s):
        if trees.text(s.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):        # (never, at run time)
            for n in s.body:
                for a in n.names if isinstance(n, (ast.Import, ast.ImportFrom)) else ():
                    self.store((a.asname or a.name).split(".")[0], ANY)
            return self.block(s.orelse)
        self.awaited(self.ev(s.test), s.test)
        env = self.f.vars
        yes, no = self.narrow(s.test, True), self.narrow(s.test, False)
        text = trees.text(s.test)
        of = [self.type_names[n.id] for n in trees.walk(s.test) if isinstance(n, ast.Name) and n.id in self.type_names]
        other = "issubclass(" in text or bool(of)
        for x in of:
            if x in env:
                env[x] = ANY
        never = self.dead(s.test, True), self.dead(s.test, False)
        if "version_info" in text or "platform" in text:         # what it imports there may not be here
            self.trying += 1
            try:
                return self.either(s, env, yes, no, never, other)
            finally:
                self.trying -= 1
        self.either(s, env, yes, no, never, other)

    def either(self, s, env, yes, no, never, mute) -> None:
        one, two = [], []
        kept = self.perhaps(s.test)
        f, lost = self.f, self.f.lost
        out1 = out2 = False
        with self.unsure():
            if truth(s.test) is not False:
                with self.unheard() if never[0] or mute else contextlib.nullcontext():
                    one = self.way(env, s.body, lambda: self.f.vars.update({**kept, **yes}))
            out1, f.lost = f.lost, lost
            if truth(s.test) is not True:
                with self.unheard() if never[1] or mute else contextlib.nullcontext():
                    two = self.way(env, s.orelse, lambda: self.f.vars.update({**kept, **no}))
            out2, f.lost = f.lost, lost
        if f.node is not None and (one or two) and not (one and not (never[0] or out1)) and not (two and not (never[1] or out2)):
            f.lost = True
        self.untaken(env, kept, s.body, one)
        self.untaken(env, kept, s.orelse, two)
        if one and two:                  # (if one way does not come back, nothing is known about a value that only it can take)
            self.untaken(env, yes, s.body, one)
            self.untaken(env, no, s.orelse, two)
        ends = one + two
        if len(ends) < 2:
            self.sure = None
        self.settle(ends)

    def perhaps(self, test) -> dict:
        """Variables that are None so far, in a function that asks elsewhere whether they are: `test` may say it in other
        words (has_x = x is not None)."""
        if self.f.node is None:
            return {}
        none = [n for n, t in self.f.vars.items() if isinstance(t, P) and t.name == "None"]
        if not none:
            return {}
        here = {n.id for n in trees.walk(test) if isinstance(n, ast.Name)}
        return {n: ANY for n in none if n not in here and n in asked(self.f.node)}

    def untaken(self, env, narrowed, body, ends):
        """A way through the program that nothing has taken so far says nothing about a variable."""
        for n, t in narrowed.items():
            if t is ANY and env.get(n) not in (None, ANY) and n not in self.names_in(ast.Module(body, [])):
                for x in ends:
                    if x.get(n) is ANY:
                        x[n] = env[n]
        return ends

    def narrow(self, test, yes: bool) -> dict:
        """What the variables are where `test` is true (or false)."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.narrow(test.operand, not yes)
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) == yes:
            out, kept = {}, self.f.vars
            for x in test.values:
                out.update(self.narrow(x, yes))
                self.f.vars = {**kept, **out}
            self.f.vars = kept
            return out
        if isinstance(test, ast.Name):
            t = self.f.vars.get(test.id)
            return {test.id: self.without(t, "None")} if yes and t is not None else {}
        if isinstance(test, ast.NamedExpr):
            return self.narrow(test.target, yes)
        of, what = self.kind_test(test)
        if what is not None and isinstance(of, ast.Name):
            t = self.f.vars.get(of.id)
            if t is None or t is ANY:
                return {}
            keep = [x for x in members(t) if what(x) in (None, yes)]
            if what(None) == "?":
                return {of.id: ANY}
            return {of.id: (keep[0] if len(keep) == 1 else Un(keep)) if keep else ANY}
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, (ast.Name, ast.NamedExpr)):
            name = test.left.id if isinstance(test.left, ast.Name) else test.left.target.id
            t = self.f.vars.get(name)
            right = test.comparators[0]
            if t is not None and isinstance(right, ast.Constant) and right.value is None:
                is_none = isinstance(test.ops[0], (ast.Is, ast.Eq)) == yes
                if isinstance(test.ops[0], (ast.Is, ast.Eq, ast.IsNot, ast.NotEq)):
                    return {name: NONE if is_none else self.without(t, "None")}
            if t is not None and yes and isinstance(test.ops[0], (ast.Eq, ast.Is, ast.In)):
                return {name: self.widen(t)}
            return {}
        # some other test of the variables in it (`if type(x) is str`, `if hasattr(x, ...)`, `if callable(x)`)
        if isinstance(test, (ast.Call, ast.Compare)):
            return {n.id: ANY for n in trees.walk(test) if isinstance(n, ast.Name) and isinstance(self.f.vars.get(n.id), Un)}
        return {}

    def kind_test(self, test):
        """(x, f) of a test that asks what kind of thing x is: f says of one of the kinds of x how the test comes out, None: both ways."""
        def kinds(e):
            es = e.elts if isinstance(e, (ast.Tuple, ast.List, ast.Set)) else [e]
            ks = {k.id for k in es} if all(isinstance(k, ast.Name) for k in es) else None
            return ks if ks and ks <= {*PY, *SAMPLES} - {"None"} | {c.name for c in self.classes} else None

        if isinstance(test, ast.Call) and isinstance(test.func, ast.Name):
            if test.func.id == "isinstance" and len(test.args) == 2:
                ks = kinds(test.args[1])
                return test.args[0], (lambda x: x and self.is_a(x, ks)) if ks else lambda x: None if x else "?"
            if test.func.id == "callable" and len(test.args) == 1:
                return test.args[0], lambda x: False if isinstance(x, (P, Seq, Map, Tup)) else True if isinstance(x, (Func, Cls, Bound)) else None
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            op, l, r = test.ops[0], test.left, test.comparators[0]
            if isinstance(l, ast.Call) and isinstance(l.func, ast.Name) and l.func.id == "type" and len(l.args) == 1:
                if isinstance(op, (ast.Is, ast.Eq, ast.IsNot, ast.NotEq, ast.In, ast.NotIn)):
                    ks, yes = kinds(r), isinstance(op, (ast.Is, ast.Eq, ast.In))

                    def exact(x):
                        if x is None:
                            return None if ks else "?"
                        got = self.is_a(x, ks) if ks else None
                        if isinstance(x, P) and x.name == "bool" and got:
                            got = "bool" in ks
                        return None if got is None or isinstance(x, Inst) and got else got == yes
                    return l.args[0], exact
            elif isinstance(op, (ast.In, ast.Eq)):
                try:
                    v = ast.literal_eval(r)
                except (ValueError, TypeError, SyntaxError):
                    return None, None
                if isinstance(op, ast.In) and not (isinstance(v, (tuple, list, set)) and v):
                    return None, None
                is_one = {self.group(P(type(x).__name__)) for x in (v if isinstance(op, ast.In) else [v])}
                if is_one <= {"num", "str", "None", "bytes"}:
                    return l, lambda x: False if isinstance(x, P) and self.group(x) not in is_one or isinstance(x, (Seq, Map, Func)) else None
        return None, None

    def dead(self, test, yes: bool) -> bool:
        """Does the test never come out this way, by what is known so far of the values in it? What is found there says little."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.dead(test.operand, not yes)
        if isinstance(test, ast.BoolOp):
            return (any if isinstance(test.op, ast.And) == yes else all)(self.dead(x, yes) for x in test.values)
        if isinstance(test, ast.Name):
            t = self.f.vars.get(test.id)
            return isinstance(t, P) and (t.name == "None" and yes or t.name == "bool" and t.val is not ... and t.val != yes)
        of, what = self.kind_test(test)
        if what is None:
            if not (isinstance(test, ast.Compare) and isinstance(test.ops[0], (ast.Is, ast.IsNot)) and isinstance(
                    test.comparators[0], ast.Constant) and test.comparators[0].value is None):
                return False
            of, what = test.left, lambda x: isinstance(x, P) and x.name == "None" if isinstance(x, (P, Seq, Map, Tup)) else None
            yes = yes == isinstance(test.ops[0], ast.Is)
        if isinstance(of, ast.Name):
            t = self.f.vars.get(of.id, ANY)
        elif isinstance(of, (ast.Attribute, ast.Subscript)) and not any(isinstance(n, (ast.Call, ast.NamedExpr)) for n in trees.walk(of)):
            with self.unheard():
                t = self.ev(of)
        else:
            return False
        return t is not ANY and t is not None and all(what(x) is (not yes) for x in members(t))

    def is_a(self, x, kinds):
        if isinstance(x, P):
            return x.name in kinds or x.name == "bool" and "int" in kinds
        if isinstance(x, (Seq, Map)):
            return x.kind in kinds or isinstance(x, Map) and "dict" in kinds
        if isinstance(x, Tup):
            return "tuple" in kinds
        if isinstance(x, Inst):
            return any(c.name in kinds for c in x.cls.mro()) or (None if x.cls.vague() else False)
        if isinstance(x, (Func, Cls, Bound, Mod)) and kinds <= {*PY, *SAMPLES}:
            return False
        return None

    def without(self, t, name):
        keep = [x for x in members(t) if not (isinstance(x, P) and x.name == name)]
        return (keep[0] if len(keep) == 1 else Un(keep)) if keep else ANY

    def widen(self, t):
        return t if isinstance(t, Un) else ANY if t is ANY else t

    def loop(self, body, orelse, first, again, test=None) -> None:
        """`first` gives the loop variables their values; `test`: the condition of a `while`."""
        f = self.f
        lost = f.lost
        start = dict(f.vars)
        endless = test is not None and truth(test) is True
        kept = f.breaks, f.continues
        sure = self.sure
        self.sure = self.quiet + 1 if self.quiet == 0 else None
        self.quiet += 1
        self.passes += 1
        try:
            f.breaks, f.continues = [], []
            first()
            ends = self.way(f.vars, body) if f.alive else []
            f.vars, f.alive = self.merge([start, *ends, *f.continues]), True
        finally:
            self.quiet -= 1
            self.passes -= 1
            self.sure = sure
        f.breaks, f.continues = [], []
        before = dict(f.vars)
        with self.unsure():
            first()
            ends = self.way(f.vars, body)
        done = [before] if endless is False else []
        done += [*ends, *f.continues] if not endless else []
        breaks = f.breaks
        f.breaks, f.continues = kept
        f.lost = lost
        if done:
            if test is not None:
                done = [{**e, **self.narrowed(e, test)} for e in done]
            self.settle(done)
            self.block(orelse)
            done = [f.vars] if f.alive else []
        self.settle(done + breaks)

    def narrowed(self, env, test) -> dict:
        kept, self.f.vars = self.f.vars, env
        out = self.narrow(test, False)
        self.f.vars = kept
        return out

    def st_While(self, s):
        def first():
            self.ev(s.test)
            self.f.vars.update(self.narrow(s.test, True))
        self.loop(s.body, s.orelse, first, None, s.test)

    def st_For(self, s):
        it = self.ev(s.iter)
        elem = self.items_of(it, s.iter)
        stop = self.stop(s.iter) if self.can() else None
        items = it.items if isinstance(it, (Tup, Seq)) else None

        def first():
            e = self.items_of(it, s.iter) if elem is not ANY else ANY
            self.pairs(s.target, it, s.iter)
            self.assign(s.target, e, s.iter)
        self.loop(s.body, s.orelse, first, None)
        if stop is not None:
            self.past_end(s.target, s.body, stop)
        if items and len(items) <= 16 and not s.orelse and self.f.alive and self.can():
            self.each(s, items)

    def pairs(self, target, t, node) -> None:
        """`for k, v in d:`, which goes over the keys alone."""
        if isinstance(target, ast.Tuple) and isinstance(t, Map) and isinstance(t.key, P) and len(target.elts) == 2 and not any(
                isinstance(k, str) and len(k) == 2 for k in t.at):
            self.report("E0201", f"this loop goes over the keys of the dict, which are {show(t.key)}", node, f"{trees.text(node)[:40]}.items()")

    def each(self, s, items) -> None:
        """The body of a loop over items that are written out, once for each item."""
        f = self.f
        kept = dict(f.vars), f.breaks, f.continues, self.quiet, self.sure, set(f.maybe)
        lost = f.lost
        self.quiet += 1
        try:
            for x in items:
                f.vars, f.alive, f.breaks, f.continues, f.lost = dict(kept[0]), True, [], [], lost
                self.sure = self.quiet
                self.assign(s.target, x, s.iter)
                self.block(s.body)
        finally:
            f.vars, f.breaks, f.continues, self.quiet, self.sure, f.maybe = kept
            f.alive, f.lost = True, lost

    def stop(self, e):
        """Where a `range(...)` ends: a number, or an int that is so much more than the length of something."""
        if not (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "range" and 1 <= len(e.args) <= 2
                and not e.keywords):
            return None
        x = e.args[-1]
        try:
            n = number(x)
            if len(e.args) == 2 and number(e.args[0]) >= n:
                return None
            return n
        except ValueError:
            pass
        k = 0
        while isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Add, ast.Sub)) and isinstance(x.right, ast.Constant) and \
                isinstance(x.right.value, int):
            k += x.right.value if isinstance(x.op, ast.Add) else -x.right.value
            x = x.left
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "len" and len(x.args) == 1 and \
                isinstance(x.args[0], ast.Name):
            return (x.args[0].id, k)
        t = self.ev(e.args[-1])
        return t.of if isinstance(t, P) else None

    def past_end(self, target, body, stop) -> None:
        """`xs[i]` in `for i in range(len(xs) + 1)`: the last time through, there is no such item."""
        if not isinstance(target, ast.Name) or leaves(body):
            return
        stored = {n.id for s in body for n in trees.walk(s) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
        if target.id in stored:
            return
        for x in certain(body, target.id):
            c, k = 0, x.slice
            if isinstance(k, ast.BinOp) and isinstance(k.op, (ast.Add, ast.Sub)) and isinstance(k.right, ast.Constant) and \
                    isinstance(k.right.value, int):
                c, k = k.right.value if isinstance(k.op, ast.Add) else -k.right.value, k.left
            if not (isinstance(k, ast.Name) and k.id == target.id):
                continue
            if any(isinstance(n, ast.Call) or isinstance(n, ast.Name) and n.id in stored for n in trees.walk(x.value)):
                continue
            self.quiet += 1
            try:
                t = self.ev(x.value)
            finally:
                self.quiet -= 1
            if isinstance(stop, int):
                size = t.size if isinstance(t, Seq) and t.kind in ("list", "tuple") else len(t.items) if isinstance(t, Tup) else None
                if size is None or stop - 1 + c < size:
                    continue
                what = f"has {size} item(s)"
            elif len(stop) == 2:
                if not (isinstance(x.value, ast.Name) and x.value.id == stop[0] and stop[1] - 1 + c >= 0 and
                        (isinstance(t, Seq) and t.kind in ("list", "tuple") or isinstance(t, P) and t.name == "str")):
                    continue
                if isinstance(t, Seq) and any(
                        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                        and n.func.value.id == stop[0] for s in body for n in trees.walk(s)):
                    continue
                what = "has fewer items"
            else:
                if t is not stop[0] or t.version != stop[1] or stop[2] - 1 + c < 0:
                    continue
                what = "has fewer items"
            self.report("E0301", f"`{trees.text(x)}` is past the end the last time through this loop: "
                                 f"`{trees.text(x.value)}` {what}", x, "let the loop end earlier, or test the index first")

    st_AsyncFor = st_For

    def st_With(self, s):
        for i in s.items:
            t = self.ev(i.context_expr)
            self.opens(t, i.context_expr, "__aenter__" if isinstance(s, ast.AsyncWith) else "__enter__")
            if i.optional_vars is not None:
                if isinstance(t, Inst) and t.cls.find("__enter__") is not None:
                    t = self.method(t, "__enter__", [], i.context_expr)
                elif not isinstance(t, XI):
                    t = ANY
                self.assign(i.optional_vars, t, i.context_expr)
        self.block(s.body)

    st_AsyncWith = st_With

    def opens(self, t, e, name) -> None:
        what = trees.text(e)
        if what.endswith(".acquire()") and name == "__enter__" and "acquire" not in self.named:
            self.report("E0201", f"`with {what}`: `.acquire()` gives a bool", e, f"with {what[:-10]}")
        elif all(isinstance(m, (P, Seq, Map, Tup, Func, Bound, Cls)) or isinstance(m, Inst) and m.cls.find(name) is None and not m.cls.vague()
                 and not m.cls.enum and not self.loose_held and m.cls.created and name not in self.stored for m in members(t)) and not (
                isinstance(t, (Func, Cls)) and name == "__aenter__"):
            self.report("E0201", f"`with` needs an object that has `{name}`, got {show(t)}", e,
                        "call it" if isinstance(t, (Func, Bound, Cls)) else "async with" if isinstance(t, Inst) and t.cls.find("__aenter__") else None)

    def st_TypeAlias(self, s):
        self.store(s.name.id, ANY)

    def st_Try(self, s):
        f = self.f
        lost = f.lost
        names = [None if h.type is None else trees.text(h.type) for h in s.handlers]
        guard = any(n is None or any(x in n for x in CATCHES) for n in names)
        start = dict(f.vars)
        self.quiet += guard
        self.trying += bool(s.handlers)
        states = [dict(f.vars)]
        for st in s.body:
            if not f.alive:
                break
            self.block([st])
            states.append(dict(f.vars))
        self.quiet -= guard
        self.trying -= bool(s.handlers)
        f.lost = lost
        ends = []
        if f.alive:
            self.block(s.orelse)
            if f.alive:
                ends.append(f.vars)
        kept = set(f.maybe)
        some = self.merge(states)
        f.maybe = kept | (set(some) - set(start))
        for h in s.handlers:
            with self.unsure():
                ends += self.way(some, h.body, (lambda h=h: self.assign_name(h.name, ANY)) if h.name else None)
        if s.handlers:
            self.sure = None
        if s.finalbody:
            alive = bool(ends)
            f.vars, f.alive = self.merge(ends or [some]), True
            self.block(s.finalbody)
            f.alive = f.alive and alive
        else:
            self.settle(ends)

    st_TryStar = st_Try

    def assign_name(self, name, t):
        self.store(name, t)

    def st_Match(self, s):
        self.ev(s.subject)
        self.sure = None
        env, ends, all_ = self.f.vars, [], False
        for c in s.cases:
            def bind(c=c):
                for n in trees.walk(c.pattern):
                    for x in (getattr(n, "name", None), getattr(n, "rest", None)):
                        if isinstance(x, str):
                            self.store(x, ANY)
                if isinstance(s.subject, ast.Name):
                    self.f.vars[s.subject.id] = ANY
                if c.guard is not None:
                    self.ev(c.guard)
            ends += self.way(env, c.body, bind)
            all_ = all_ or isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None and c.guard is None
        self.settle(ends + ([] if all_ else [env]))

    def st_Import(self, s):
        for a in s.names:
            t = self.module(a.name, s)
            top = a.name.split(".")[0]
            if a.asname is None and top != a.name:
                t = self.module(top, s)
            self.store(a.asname or top, t)

    def st_ImportFrom(self, s):
        m = self.module(s.module, s) if s.module and not s.level else ANY
        for a in s.names:
            t = ANY
            if isinstance(m, Mod):
                if hasattr(m.mod, a.name):
                    t = wrap(getattr(m.mod, a.name))
                elif self.trying:
                    pass
                elif importlib.util.find_spec(f"{m.mod.__name__}.{a.name}") is None if hasattr(m.mod, "__path__") else True:
                    self.report("E0101", f"module `{s.module}` has no `{a.name}`", s, near(a.name, dir(m.mod)))
            self.store(a.asname or a.name, t)

    def module(self, name, node):
        top = name.split(".")[0]
        if top in self.files:
            return ANY
        if self.torch is not None and name in TORCH:
            try:
                return Mod(importlib.import_module(name))
            except Exception:
                return ANY
        if top in sys.stdlib_module_names:
            if not harmless(name):
                return ANY
            try:
                return Mod(importlib.import_module(name))
            except Exception:
                return ANY
        try:
            if not self.quiet and not self.trying and not self.paths and top not in self.files and importlib.util.find_spec(top) is None:
                fix = near(top, sys.stdlib_module_names, 0.85)
                self.report("E0101", f"there is no module `{top}`" + ("" if fix else " (not installed for this Python)"), node,
                            fix or f"pip install {PYPI.get(top, top)}, or run Aleron with the project's Python: python -m aleron")
        except (ImportError, ValueError):
            pass
        return ANY

    def st_FunctionDef(self, s):
        f = Func(s, self.f, s.name)
        pos = [*s.args.posonlyargs, *s.args.args]
        for a, d in zip(pos[len(pos) - len(s.args.defaults):], s.args.defaults):
            f.defaults[a.arg] = self.ev(d)
        for a, d in zip(s.args.kwonlyargs, s.args.kw_defaults):
            if d is not None:
                f.defaults[a.arg] = self.ev(d)
        t = f
        for d in reversed(s.decorator_list):
            name = trees.text(d.func if isinstance(d, ast.Call) else d).split(".")[-1]
            if name == "abstractmethod" and isinstance(t, Func):
                t.abstract = True
            if name in ("staticmethod", "classmethod") and isinstance(t, Func):
                t.how = name[:-6]
            elif name in ("property", "cached_property") and isinstance(t, Func):
                t.how = "property"
            elif name in ("lru_cache", "cache") and isinstance(t, Func):
                t.hashes = True
            elif name in ("lru_cache", "cache", "wraps", "abstractmethod", "override", "total_ordering", "singledispatch"):
                pass
            elif name in ("setter", "getter", "deleter"):
                old = self.f.vars.get(s.name)
                if isinstance(old, Func) and name == "setter":
                    self.f.vars[s.name] = old = old.bind(old.me)
                    old.settable = True
                return
            else:
                dt = self.ev(d)
                try:
                    t = self.call(dt, [t], {}, d) if isinstance(dt, Func) else ANY
                except Wrong:
                    t = ANY
        self.store(s.name, t)
        if self.f.kind != "class":
            self.know(f)

    st_AsyncFunctionDef = st_FunctionDef

    def know(self, f) -> None:
        if not any(x.node is f.node for x in self.funcs):
            self.funcs.append(f)

    def net(self, b, s) -> bool:
        """Is the base class `nn.Module`, of a class whose attributes are all written out?"""
        return self.torch is not None and b.obj is self.torch.nn.Module and not any(
            isinstance(n, ast.Attribute) and n.attr.startswith(("register_", "add_module", "set_submodule")) for n in trees.walk(s))

    def st_ClassDef(self, s):
        bases = []
        for b in s.bases:
            t = self.ev(b.value if isinstance(b, ast.Subscript) else b)
            if isinstance(b, ast.Subscript) and not isinstance(t, Cls):
                if isinstance(t, Ext) and getattr(t.obj, "__name__", "") in ("Generic", "Protocol"):
                    continue                # class Stack(Generic[T])
                t = ANY
            bases.append(t)
        typed = len(bases) == 1 and isinstance(bases[0], Ext) and getattr(bases[0].obj, "__name__", "") == "NamedTuple"
        if typed:
            bases = []
        plain_ext = [b for b in bases if isinstance(b, Ext) and isinstance(b.obj, type)
                     and (b.obj is object or self.net(b, s) or issubclass(b.obj, BaseException) or b.obj.__name__ in ("ABC", "Protocol", *ENUMS))]
        enum = any(isinstance(b, Ext) and b.obj.__name__ in ENUMS for b in plain_ext) or any(isinstance(b, Cls) and b.enum for b in bases)
        if enum:                            # class Color(str, Enum)
            plain_ext += [b for b in bases if isinstance(b, Ext) and b.obj in (str, int, float)]
        opaque = any(not isinstance(b, Cls) and b not in plain_ext for b in bases) or any(k.arg != "metaclass" or trees.text(k.value).split(".")[-1] != "ABCMeta" for k in s.keywords)
        c = Cls(s.name, [b for b in bases if isinstance(b, (Cls, Ext))], opaque)
        self.classes.append(c)
        c.enum = enum
        c.mixed = enum and any(isinstance(b, Ext) and b.obj.__name__ not in ("ABC", "Enum") or isinstance(b, Cls) and b.mixed for b in bases)
        c.error = any(isinstance(b, Ext) and issubclass(b.obj, BaseException) for b in plain_ext) or \
            any(isinstance(b, Cls) and getattr(b, "error", False) for b in bases)
        for d in s.decorator_list:
            name = trees.text(d.func if isinstance(d, ast.Call) else d).split(".")[-1]
            if name == "dataclass":
                c.fields = [x for b in c.bases if isinstance(b, Cls) and b.fields for x in b.fields]
                c.frozen = any(k.arg == "frozen" and isinstance(k.value, ast.Constant) and k.value.value is True for k in getattr(d, "keywords", ()))
                self.dataclass(s, d, c.fields)
            elif name != "total_ordering":
                c.opaque = True
        if typed:
            c.fields = []
        f = Frame(self.f, "class", self.names_in(s))
        outer, self.f = self.f, f
        if s.name in outer.local or True:
            outer.all.setdefault(s.name, c)
        try:
            self.block(s.body)
        finally:
            self.f = outer
        c.attrs = f.vars
        for x in c.attrs.values():
            for m in members(x):
                if isinstance(m, Func) and m.cls is None and m.scope is f:
                    m.cls = c
        if c.fields is not None:
            for x in s.body:
                if isinstance(x, ast.AnnAssign) and "KW_ONLY" in trees.text(x.annotation):
                    c.opaque = True         # (which of its arguments have no place)
                elif isinstance(x, ast.AnnAssign) and isinstance(x.target, ast.Name) and "ClassVar" not in trees.text(x.annotation):
                    has = x.value is not None
                    if has and isinstance(x.value, ast.Call) and trees.text(x.value.func).endswith("field"):
                        kws = {k.arg for k in x.value.keywords}
                        has = bool(kws & {"default", "default_factory"})
                        if "init" in kws or "kw_only" in kws:
                            c.opaque = True
                    c.defaults.pop(x.target.id, None)
                    if isinstance(x.value, ast.Constant):
                        c.defaults[x.target.id] = self.type_of(x.value.value)
                    elif isinstance(x.value, ast.Call):
                        made = next((k.value for k in x.value.keywords if k.arg == "default_factory"), None)
                        if isinstance(made, ast.Name) and made.id in ("list", "dict", "set"):
                            c.defaults[x.target.id] = self.make(x, Map if made.id == "dict" else Seq, made.id)
                    if x.value is not None:
                        c.attrs.pop(x.target.id, None)
                    c.fields = [y for y in c.fields if y[0] != x.target.id] + [(x.target.id, has)]
        if typed:
            c.tup = [k for k, _ in c.fields]
        self.store(s.name, c)
        if not c.vague():
            for x in c.attrs.values():
                if isinstance(x, Func) and x.cls is c and (x.how not in (None, "property") or [a.arg for a in x.node.args.args[:1]] == ["self"]):
                    self.know(x.bind(Inst(c)) if x.how in (None, "property") else x.bind(c) if x.how == "class" else x)

    def dataclass(self, s, d, before) -> None:
        """A dataclass that Python refuses."""
        if any(k.arg == "kw_only" for k in getattr(d, "keywords", ())) or any(isinstance(x, ast.AnnAssign) and "KW_ONLY" in trees.text(x.annotation)
                                                                             for x in s.body):
            return
        given = any(has for _, has in before)
        for x in s.body:
            if not isinstance(x, ast.AnnAssign) or not isinstance(x.target, ast.Name) or "ClassVar" in trees.text(x.annotation):
                continue
            v = x.value
            call = isinstance(v, ast.Call) and isinstance(v.func, (ast.Name, ast.Attribute)) and trees.text(v.func).split(".")[-1]
            if isinstance(v, (ast.List, ast.Dict, ast.Set)) or call in ("list", "dict", "set"):
                self.report("E0201", f"`{x.target.id}`: a list, dict or set cannot be the default of a dataclass", x, "field(default_factory=list)")
            elif call == "field":
                kws = {k.arg for k in v.keywords}
                if kws & {"init", "kw_only"}:
                    return
                given = given or bool(kws & {"default", "default_factory"})
            if v is None and given and not any(k == x.target.id for k, _ in before):
                self.report("E0201", f"`{x.target.id}` has no default, but comes after one that has", x, "the fields without a default first")
            given = given or v is not None and call != "field"

    # ---- giving a value to something
    def assign(self, x, t, node) -> None:
        if isinstance(x, ast.Name):
            self.store(x.id, t)
        elif isinstance(x, (ast.Tuple, ast.List)):
            self.unpack(x.elts, t, node)
        elif isinstance(x, ast.Starred):
            self.assign(x.value, self.make(x, Seq, "list", ANY if t is ANY else t), node)
        elif isinstance(x, ast.Attribute):
            obj = self.ev(x.value)
            for m in members(obj):
                if isinstance(m, Inst) and not self.unlike and not m.cls.vague():
                    got = m.cls.find(x.attr)
                    if any(k.frozen for k in m.cls.mro()) or any(x.attr in k.tup for k in m.cls.mro() if k.tup):
                        self.report("E0201", f"the objects of `{m.cls.name}` cannot be changed", x)
                    elif isinstance(got, Func) and got.how == "property" and not got.settable and not got.abstract and not any(
                            "cached_property" in trees.text(d) for d in got.node.decorator_list) and not any(
                            m.cls in k.mro() and x.attr in k.attrs for k in self.classes if k is not m.cls):
                        self.report("E0201", f"`{x.attr}` is a property of `{m.cls.name}` without a setter", x)
                if isinstance(m, Inst):
                    m.cls.held[x.attr] = self.wider(m.cls.held.get(x.attr), t)
                elif isinstance(m, Cls):
                    m.attrs[x.attr] = self.wider(m.attrs.get(x.attr), t)
                elif isinstance(m, (P, Seq, Map, Tup)) and not isinstance(obj, Un) and x.attr != "default_factory":
                    self.report("E0101", f"{article(m)} has no attribute `{x.attr}`", x)
            if obj is ANY:
                self.escape(t)
                for c in self.classes:
                    for d in (c.held, c.attrs):
                        if x.attr in d and not isinstance(d[x.attr], Func):
                            d[x.attr] = self.wider(d[x.attr], ANY)
        elif isinstance(x, ast.Subscript):
            obj, k = self.ev(x.value), self.ev(x.slice)
            fails = []
            for m in members(obj):
                try:
                    self.set_item(m, k, t, x)
                    fails.append(None)
                except Wrong as e:
                    fails.append(e)
            if all(fails):
                self.wrong(fails[0], x)
            if obj is ANY:
                self.escape(t)

    def set_item(self, obj, k, v, node) -> None:
        if isinstance(obj, Map):
            self.hashable(k)
            return self.put_item(obj, k, v)
        if isinstance(obj, Seq) and obj.kind in ("list", "deque"):
            obj.items = None
            if isinstance(node.slice, ast.Slice):
                self.changed(obj)
                for x in members(v):
                    self.put(obj, x.elem if isinstance(x, Seq) and x.elem is not None else ANY)
                return
            self.index(obj, k)
            return self.put(obj, v)
        if isinstance(obj, (P, Tup, Seq)):
            raise Wrong("E0201", f"{article(obj)} cannot be changed in place")
        if isinstance(obj, Inst) and not obj.cls.vague():
            if obj.cls.find("__setitem__") is None:
                raise Wrong("E0201", f"{article(obj)} has no `[...] = ...`")
            self.method(obj, "__setitem__", [k, v], node)

    def unpack(self, targets, t, node) -> None:
        star = next((i for i, x in enumerate(targets) if isinstance(x, ast.Starred)), None)
        fails, gets = [], [None] * len(targets)
        for m in members(t):
            if isinstance(m, Inst) and self.tuple_of(m.cls):
                m = self.as_tuple(m)
            if isinstance(m, Tup) or isinstance(m, P) and m.name == "str" and isinstance(m.val, str):
                items = m.items if isinstance(m, Tup) else [STR] * len(m.val)
                n = len(items)
                if star is None and n != len(targets) or star is not None and n < len(targets) - 1:
                    fails.append(Wrong("E0201", f"{len(targets)} names, but {show(m)} has {n} item(s)"))
                    continue
                for i, x in enumerate(targets):
                    if star is None or i < star:
                        g = items[i]
                    elif i > star:
                        g = items[n - len(targets) + i]
                    else:
                        g = None
                        for y in items[star:n - (len(targets) - 1 - star)]:
                            g = self.join(g, y)
                    gets[i] = self.join(gets[i], g) if g is not None else gets[i]
                fails.append(None)
            else:
                try:
                    e = self.item_kind(m, node)
                    gets = [self.join(g, e) for g in gets]
                    fails.append(None)
                except Wrong as e:
                    fails.append(e)
        if fails and all(fails):
            self.wrong(fails[0], node)
        for x, g in zip(targets, gets):
            self.assign(x, g if g is not None else ANY, node)

    # ---- iteration
    def items_of(self, t, node):
        """What a `for` over this gives."""
        out, fails = None, []
        for m in members(t):
            try:
                out = self.join(out, self.item_kind(m, node))
                fails.append(None)
            except Wrong as e:
                fails.append(e)
        if all(fails):
            return self.wrong(fails[0], node)
        return out if out is not None else ANY

    def item_kind(self, t, node):
        if isinstance(t, Inst) and self.tuple_of(t.cls):
            t = self.as_tuple(t)
        if isinstance(t, Seq):
            return t.elem if t.elem is not None else ANY
        if isinstance(t, Map):
            return t.key if t.key is not None else ANY
        if isinstance(t, Tup):
            out = None
            for x in t.items:
                out = self.join(out, self.loosen(x))
            return out if out is not None else ANY
        if isinstance(t, P):
            if t.name == "str":
                return STR
            if t.name == "bytes":
                return INT
            raise Wrong("E0201", f"{article(t)} cannot be iterated over",
                        "range(n) counts up to n" if t.name == "int" else None)
        if isinstance(t, Cls):
            if t.enum:
                return ANY if t.mixed else Inst(t)
            if not t.vague():
                raise Wrong("E0201", f"{show(t)} cannot be iterated over")
        if isinstance(t, (Func, Bound)):
            raise Wrong("E0201", f"{show(t)} cannot be iterated over: call it")
        if isinstance(t, Inst) and not t.cls.vague():
            if t.cls.find("__iter__") is not None:
                got = self.method(t, "__iter__", [], node)
                if isinstance(got, Inst):
                    return self.method(got, "__next__", [], node) if got.cls.find("__next__") is not None else ANY
                return self.peek(got)
            if t.cls.find("__getitem__") is None:
                raise Wrong("E0201", f"{article(t)} cannot be iterated over")
        if isinstance(t, XI) and t.cls is TEXT_FILE[1]:
            raise Wrong("E0201", "the file is open for writing: nothing can be read from it", "open(path)")
        if isinstance(t, XI) and t.cls.__name__ in ("TextIOWrapper", "StringIO"):
            return STR
        if isinstance(t, XI) and t.cls in CHECKED and not hasattr(t.cls, "__iter__") and not hasattr(t.cls, "__getitem__"):
            raise Wrong("E0201", f"{article(t)} cannot be iterated over", "`await` it" if t.cls is CORO else None)
        if isinstance(t, XI) and t.cls.__name__ == "DictReader":
            return self.make(node, Map, "dict", STR, STR)
        if hasattr(t, "sig") and self.torch.is_tensor(t):
            return type(t)(t.cls)
        return ANY

    # ---- expressions
    def ev(self, e, load=False):
        self.tick()
        m = getattr(self, "ex_" + type(e).__name__, None)
        if m is None:
            for x in trees.children(e):
                if isinstance(x, ast.expr):
                    self.ev(x)
            return ANY
        return m(e)

    def ex_Constant(self, e):
        v = e.value
        if v is None:
            return NONE
        n = type(v).__name__
        return P(n, v) if n in SAMPLES else ANY

    def ex_Name(self, e):
        return self.load(e.id, e)

    def ex_NamedExpr(self, e):
        t = self.ev(e.value)
        self.store(e.target.id, t)
        return t

    def ex_Tuple(self, e):
        if any(isinstance(x, ast.Starred) for x in e.elts):
            elem = None
            for x in e.elts:
                t = self.ev(x.value) if isinstance(x, ast.Starred) else self.ev(x)
                elem = self.join(elem, self.items_of(t, x) if isinstance(x, ast.Starred) else t)
            return self.make(e, Seq, "tuple", elem)
        return Tup([self.ev(x) for x in e.elts])

    def literal(self, e, kind):
        new = (id(e), Seq, kind) not in self.made
        out = self.make(e, Seq, kind)
        if new and not any(isinstance(x, ast.Starred) for x in e.elts):
            out.size, out.items = len(e.elts), []
        for x in e.elts:
            if isinstance(x, ast.Starred):
                self.put(out, self.items_of(self.ev(x.value), x))
            else:
                t = self.ev(x)
                if kind == "set":
                    try:
                        self.hashable(t)
                    except Wrong as w:
                        self.wrong(w, x)
                self.put(out, t)
                if out.items is not None and out.size == len(e.elts) > len(out.items):
                    out.items.append(t)
        return out

    def ex_List(self, e):
        return self.literal(e, "list")

    def ex_Set(self, e):
        return self.literal(e, "set")

    def ex_Dict(self, e):
        out = self.make(e, Map, "dict")
        out.home = None if e.keys else self.f
        for k, v in zip(e.keys, e.values):
            if k is None:
                t = self.ev(v)
                for m in members(t):
                    if isinstance(m, Map):
                        self.put_all(out, m)
                    elif not isinstance(m, Map):
                        self.escape(out)
            else:
                kt, vt = self.ev(k), self.ev(v)
                try:
                    self.hashable(kt)
                except Wrong as w:
                    self.wrong(w, k)
                self.put_item(out, kt, vt)
        return out

    def hashable(self, t) -> None:
        bad = [x for x in members(t) if isinstance(x, (Seq, Map)) and x.kind not in ("tuple", "frozenset", "range", "iter")]
        if bad and len(bad) == len(members(t)):
            raise Wrong("E0201", f"{article(bad[0])} cannot be a key or an item of a set",
                        "a tuple can: tuple(xs)" if isinstance(bad[0], Seq) else None)

    def ex_JoinedStr(self, e):
        for x in e.values:
            self.ev(x)
        return STR

    def ex_FormattedValue(self, e):
        t = self.ev(e.value)
        self.awaited(t, e.value)
        spec = e.format_spec
        if spec is not None:
            parts = spec.values if isinstance(spec, ast.JoinedStr) else [spec]
            if all(isinstance(x, ast.Constant) and not LONG.search(x.value) for x in parts) and e.conversion == -1:
                text = "".join(x.value for x in parts)
                fails = 0
                for m in members(t):
                    try:
                        if isinstance(m, (Seq, Map)):
                            format(EMPTY.get(m.kind, []), text)
                        else:
                            format(sample(m), text)
                    except (ValueError, TypeError):
                        fails += 1
                    except NoSample:
                        pass
                if text and fails == len(members(t)):
                    self.report("E0201", f"`{{...:{text}}}` cannot format {article(t)}", e.value)
            else:
                self.ev(spec)
        return STR

    def ex_Starred(self, e):
        return self.ev(e.value)

    def ex_IfExp(self, e):
        self.ev(e.test)
        env = dict(self.f.vars)
        with self.unsure():
            kept = self.perhaps(e.test)
            never = self.dead(e.test, True), self.dead(e.test, False)
            self.f.vars.update({**kept, **self.narrow(e.test, True)})
            with self.unheard() if never[0] else contextlib.nullcontext():
                a = self.got(e.body)
            self.f.vars = {**env, **{k: v for k, v in self.f.vars.items() if k not in env}}
            self.f.vars.update({**kept, **self.narrow(e.test, False)})
            with self.unheard() if never[1] else contextlib.nullcontext():
                b = self.got(e.orelse)
        self.f.vars = {**env, **{k: v for k, v in self.f.vars.items() if k not in env}}
        if a is None and b is None:
            raise Bottom
        return self.join(a, b)

    def awaited(self, t, e) -> None:
        """An `await` that is missing where a value is used."""
        if isinstance(t, XI) and t.cls is CORO:
            self.report("E0201", f"`{trees.text(e)[:40]}` is a coroutine, not its result", e, f"await {trees.text(e)[:50]}")
        if isinstance(t, Bound) and isinstance(e, ast.Attribute) and isinstance(t.obj, (P, Seq, Map, Tup)):
            self.report("E0201", f"`{trees.text(e)[:40]}` is a method, not its result", e, f"{trees.text(e)[:50]}()")

    def ex_BoolOp(self, e):
        out, env, never = None, dict(self.f.vars), False
        for k, x in enumerate(e.values):
            with self.unheard() if never else self.unsure() if k else contextlib.nullcontext():
                t = self.got(x) if k else self.ev(x)
            if t is None:
                break
            never = never or k < len(e.values) - 1 and self.dead(x, isinstance(e.op, ast.And))
            if isinstance(e.op, ast.Or) and k < len(e.values) - 1:
                t = self.without(t, "None") if t is not NONE and isinstance(t, Un) else None if t is NONE else t
            out = self.join(out, t)
            self.f.vars.update(self.narrow(x, isinstance(e.op, ast.And)))
        self.f.vars = {**env, **{k: v for k, v in self.f.vars.items() if k not in env}}
        return out if out is not None else ANY

    def ex_UnaryOp(self, e):
        t = self.ev(e.operand)
        self.awaited(t, e.operand)
        if isinstance(e.op, ast.Not):
            return BOOL
        op, sign = {ast.USub: (operator.neg, "-"), ast.UAdd: (operator.pos, "+"), ast.Invert: (operator.invert, "~")}[type(e.op)]
        out, fails = None, 0
        for m in members(t):
            if isinstance(m, Inst) and not m.cls.vague() and m.cls.find({"-": "__neg__", "+": "__pos__", "~": "__invert__"}[sign]):
                out = ANY
                continue
            if isinstance(m, P):
                try:
                    v = op(sample(m))
                    out = self.join(out, P(type(v).__name__, v if m.val is not ... else ...))
                    continue
                except TypeError:
                    pass
            elif isinstance(m, (Seq, Map)) and m.kind == "Counter":
                out = ANY
                continue
            elif not isinstance(m, (Seq, Map, Tup)) and not (isinstance(m, Inst) and not m.cls.vague()):
                out = ANY
                continue
            fails += 1
        if fails == len(members(t)):
            return self.wrong(Wrong("E0201", f"`{sign}` is not defined for {show(t)}"), e)
        return out if out is not None else ANY

    def ex_BinOp(self, e):
        l, r = self.ev(e.left), self.ev(e.right)
        self.awaited(l, e.left)
        self.awaited(r, e.right)
        for x in (e.left, e.right):         # d.get(k, "0") + 1
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr in ("get", "pop", "setdefault") and len(
                    x.args) == 2 and isinstance(x.args[1], ast.Constant) and x.args[1].value is not None:
                a, b = (self.ev(y) if y is x.args[1] else t for y, t in (
                    (x.args[1] if x is e.left else None, l), (x.args[1] if x is e.right else None, r)))
                if a is not ANY and b is not ANY and not isinstance(a, Un) and not isinstance(b, Un):
                    try:
                        self.op1(*OPS[type(e.op)], a, b, e)
                    except Wrong as w:
                        return self.wrong(w, e)
        return self.binop(e.op, l, r, e)

    def binop(self, op, l, r, e, aug=False):
        sign, fn = OPS[type(op)]
        if isinstance(l, P) and isinstance(r, P) and l.of and sign in "+-" and type(r.val) is int:
            s, v, k = l.of
            return P("int", of=(s, v, k + r.val if sign == "+" else k - r.val))
        if l is ANY or r is ANY:
            x = r if l is ANY else l
            if sign in ("-", "/", "//", "**") and self.plain_add and not (sign == "/" and x is r and isinstance(x, P)) and (      # Path / "x"
                    isinstance(x, Seq) and x.kind == "list" or isinstance(x, Tup) or isinstance(x, P) and x.name == "str"):
                return self.wrong(Wrong("E0201", f"`{sign}` is not defined for {show(x)}"), e)
            if sign == "+" and self.plain_add:
                for x in (l, r):
                    if isinstance(x, P) and x.name == "str":
                        return STR
                    if isinstance(x, Seq) and x.kind == "list":
                        return self.make(e, Seq, "list", ANY)
            return STR if sign == "%" and isinstance(l, P) and l.name == "str" else ANY
        out, bad, good = None, None, False
        for a in members(l):
            for b in members(r):
                try:
                    out = self.join(out, self.op1(sign, fn, a, b, e))
                    good = True
                except Wrong as w:
                    bad = bad or w
        if not good and bad is not None:
            self.wrong(bad, e)               # what it was meant to give: nothing at all here would hide the fault in a loop
            return STR if any(isinstance(x, P) and x.name == "str" for x in (l, r)) and sign in "+%" else \
                P(l.name) if isinstance(l, P) else ANY if isinstance(l, Un) else l
        return out if out is not None else ANY

    def op1(self, sign, fn, a, b, e):
        def no():
            fix = None
            if sign == "+" and isinstance(a, P) and isinstance(b, P) and "str" in (a.name, b.name):
                fix = "str(x) or an f-string builds text"
            return Wrong("E0201", f"`{sign}` is not defined for {show(a)} and {show(b)}", fix)
        if sign == "%" and isinstance(a, P) and a.name == "str" and isinstance(b, Inst):
            return STR
        a, b = (self.as_tuple(x) if isinstance(x, Inst) and self.tuple_of(x.cls) and not any(
            x.cls.find(f"__{k}{DUNDER[sign]}__") for k in ("", "r", "i")) else x for x in (a, b))
        if isinstance(a, Inst) or isinstance(b, Inst):
            for x, y, name in ((a, b, f"__{DUNDER[sign]}__"), (b, a, f"__r{DUNDER[sign]}__"), (a, b, f"__i{DUNDER[sign]}__")):
                if isinstance(x, Inst):
                    if x.cls.vague() or x.cls.enum:
                        return ANY
                    if x.cls.find(name) is not None:
                        return self.method(x, name, [y], e)
            if all(isinstance(x, (Inst, P, Seq, Map, Tup)) for x in (a, b)):
                raise no()
            return ANY
        if sign == "*" and isinstance(a, Tup) and isinstance(b, P) and b.name == "int":
            return Tup(a.items * b.val) if isinstance(b.val, int) and 0 < b.val < 9 else ANY
        if sign == "%" and isinstance(a, P) and a.name == "bytes":
            return ANY
        if sign == "**" and isinstance(a, P) and isinstance(b, P) and b.name == "float" and a.name in ("int", "float") and (
                a.val is ... or a.val < 0):
            return ANY                   # (-8) ** 0.5 is a complex number
        if sign == "%" and isinstance(a, P) and a.name == "str":
            if a.val is not ... and not LONG.search(a.val) and not isinstance(b, Seq):
                try:
                    a.val % sample(b)
                except (TypeError, ValueError) as ex:
                    raise Wrong("E0201", f"`%`: {ex}")
                except (NoSample, KeyError, OverflowError):
                    pass
            return STR
        if hasattr(a, "sig") or hasattr(b, "sig"):
            return self.torch.op(sign, fn, a, b)
        if isinstance(a, P) and isinstance(b, P) and type(a.val) in (int, float) and type(b.val) in (int, float) and not a.of and not b.of \
                and sign in ("+", "-", "*", "/", "//", "%") and max(abs(a.val), abs(b.val)) <= 1 << 20:
            try:                             # sizes worked out of others: nn.Linear(H + 1, 3), C * 4 * 4
                v = fn(a.val, b.val)
            except ArithmeticError:
                return P(a.name)
            return P(type(v).__name__, v)
        try:
            x, y = loose(a), loose(b)
        except NoSample:
            for x in (a, b):
                if isinstance(x, (Func, Bound, Mod)):
                    raise no()
            return ANY
        if isinstance(a, P) and isinstance(b, P) and sign in ("**", "<<", "*") and any(isinstance(v, (int, float)) and abs(v) > 64 for v in (x, y)):
            x, y = (SAMPLES[v.name] for v in (a, b))
        try:
            v = fn(x, y)
        except TypeError:
            raise no() from None
        except (ValueError, ArithmeticError):
            return P(a.name) if isinstance(a, P) else ANY
        if type(v) in XSAMPLE or isinstance(v, XSAMPLE_PATH):
            return self.type_of(v)
        if isinstance(v, (int, float, str, bytes, complex)):
            t = self.type_of(v)
            if sign == "**" and t.name == "int" and not isinstance(y, float):
                return INT if isinstance(b, P) and isinstance(b.val, int) else ANY
            return t
        if isinstance(a, Tup) and isinstance(b, Tup):
            return Tup(a.items + b.items)
        kind = type(v).__name__ if type(v).__name__ in EMPTY else None
        if kind is None:
            return ANY
        if isinstance(v, dict):
            out = self.make(e, Map, kind)
            for x in (a, b):
                if isinstance(x, Map) and x.key is not None:
                    self.put_item(out, x.key, x.val)
            return out
        out = self.make(e, Seq, kind)
        for x in (a, b):
            if isinstance(x, (Seq, Tup)):
                t = self.item_kind(x, e) if not isinstance(x, Seq) or x.elem is not None else None
                if t is not None:
                    self.put(out, t)
        return out

    def ex_Compare(self, e):
        l = self.ev(e.left)
        out = BOOL
        for op, right in zip(e.ops, e.comparators):
            r = self.ev(right)
            if not isinstance(op, (ast.Is, ast.IsNot)) and not (isinstance(l, Bound) and isinstance(r, Bound)):
                self.awaited(l, e.left)
                self.awaited(r, right)
            if not isinstance(op, (ast.In, ast.NotIn, ast.Is, ast.IsNot)) and any(
                    hasattr(m, "sig") for x in (l, r) for m in members(x)):
                out = ANY
                if all(hasattr(x, "sig") and self.torch.is_tensor(x) or isinstance(x, P) and not (x is l and x is r) for x in (l, r)):
                    out = self.torch.op("==", operator.eq, l, r)
            elif not isinstance(op, (ast.In, ast.NotIn, ast.Is, ast.IsNot)) and (
                    self.group(l) == "?" or isinstance(l, Un)) and (self.group(r) == "?" or isinstance(r, Un) or l is ANY):
                out = ANY                # a tensor compared gives a tensor
            elif r is ANY and not isinstance(op, (ast.In, ast.NotIn, ast.Is, ast.IsNot)):
                out = ANY
            if l is not ANY and r is not ANY:
                bad, good = None, False
                for a in members(l):
                    for b in members(r):
                        try:
                            self.cmp1(op, a, b, e)
                            good = True
                        except Wrong as w:
                            bad = bad or w
                if not good and bad is not None:
                    self.wrong(bad, e)
            l = r
        return out

    def cmp1(self, op, a, b, e) -> None:
        if type(op) in CMPS:
            sign, fn, one, two = CMPS[type(op)]
            if isinstance(a, Inst) or isinstance(b, Inst):
                for x, y, name in ((a, b, one), (b, a, two)):
                    if isinstance(x, Inst):
                        if x.cls.vague() or x.cls.enum or x.cls.fields is not None or x.cls.find(f"__{name}__") is not None \
                                or x.cls.find("__lt__") is not None or x.cls.find("__gt__") is not None:
                            if x.cls.find(f"__{name}__") is not None:
                                self.method(x, f"__{name}__", [y], e)
                            return
                if not all(isinstance(x, (Inst, P, Seq, Map, Tup)) for x in (a, b)):
                    return
                raise Wrong("E0201", f"`{sign}` is not defined for {show(a)} and {show(b)}")
            try:
                x, y = (sample(a), sample(b)) if isinstance(a, Tup) and isinstance(b, Tup) else (loose(a), loose(b))
                fn(x, y)
            except NoSample:
                for x in (a, b):
                    if isinstance(x, (Func, Bound, Mod)):
                        raise Wrong("E0201", f"`{sign}` is not defined for {show(a)} and {show(b)}") from None
            except TypeError:
                raise Wrong("E0201", f"`{sign}` is not defined for {show(a)} and {show(b)}") from None
        elif isinstance(op, (ast.Eq, ast.NotEq)):
            def sort(x):
                if isinstance(x, P):
                    return "number" if x.name in ("int", "float", "bool", "complex") else x.name
                return x.kind if isinstance(x, (Seq, Map)) and x.kind in ("list", "dict", "set", "deque") else "?"
            x, y = sort(a), sort(b)
            if x != y and not {"?", "None"} & {x, y} and not (isinstance(a, Map) and isinstance(b, Map)):
                raise Wrong("E0201", f"{article(a)} is never equal to {article(b)}")
        elif isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(b, P):
                if b.name not in ("str", "bytes"):
                    raise Wrong("E0201", f"`in` needs something that holds values on its right, got {show(b)}")
                if b.name == "str" and isinstance(a, (P, Seq, Map, Tup)) and not (isinstance(a, P) and a.name == "str"):
                    raise Wrong("E0201", f"a str never contains {article(a)}")
            elif isinstance(b, (Func, Bound)):
                raise Wrong("E0201", f"`in` needs something that holds values on its right, got {show(b)}")
            elif isinstance(b, Map) and self.never(a, b.key):
                raise Wrong("E0201", f"the keys of this dict are {show(b.key)}, never {show(a)}")
            elif isinstance(b, Map) or isinstance(b, Seq) and b.kind == "set":
                self.hashable(a)

    def ex_Lambda(self, e):
        f = Func(e, self.f, "lambda")
        pos = [*e.args.posonlyargs, *e.args.args]
        for a, d in zip(pos[len(pos) - len(e.args.defaults):], e.args.defaults):
            f.defaults[a.arg] = self.ev(d)
        for a, d in zip(e.args.kwonlyargs, e.args.kw_defaults):
            if d is not None:
                f.defaults[a.arg] = self.ev(d)
        return f

    def comp(self, e, do):
        kept = dict(self.f.vars)

        def run(gens):
            if not gens:
                return do()
            g = gens[0]
            it = self.ev(g.iter)
            t = self.items_of(it, g.iter)
            self.pairs(g.target, it, g.iter)
            self.assign(g.target, t, g.iter)
            for c in g.ifs:
                self.ev(c)
                self.f.vars.update(self.narrow(c, True))
            run(gens[1:])
        with self.unsure():
            state = self.state()
            try:
                run(e.generators)
            except Bottom:
                self.back(state)
        names = {x.id for g in e.generators for x in trees.walk(g.target) if isinstance(x, ast.Name)}
        for x in trees.walk(e):
            if isinstance(x, ast.NamedExpr) and x.target.id in kept and x.target.id in self.f.vars:
                kept[x.target.id] = self.join(kept[x.target.id], self.f.vars[x.target.id])
        self.f.vars = {k: kept.get(k, v) if k in names or k in kept else v for k, v in self.f.vars.items() if k in kept or k not in names}

    def ex_ListComp(self, e, kind="list"):
        out = self.make(e, Seq, kind)
        self.comp(e, lambda: self.put(out, self.ev(e.elt)))
        return out

    def ex_SetComp(self, e):
        return self.ex_ListComp(e, "set")

    def ex_GeneratorExp(self, e):
        return self.ex_ListComp(e, "iter")

    def ex_DictComp(self, e):
        out = self.make(e, Map, "dict")

        def do():
            self.put_item(out, self.ev(e.key), self.ev(e.value))
        self.comp(e, do)
        return out

    def ex_Await(self, e):
        t = self.ev(e.value)
        if t is not ANY and all(isinstance(m, (P, Seq, Map, Tup, Func)) for m in members(t)):
            self.report("E0201", f"`await` needs a coroutine, got {show(t)}", e, "call it" if isinstance(t, Func) else None)
        return ANY

    def ex_Yield(self, e):
        t = self.ev(e.value) if e.value is not None else NONE
        self.f.yields = self.join(self.f.yields, t)
        return ANY

    def ex_YieldFrom(self, e):
        t = self.items_of(self.ev(e.value), e.value)
        self.f.yields = self.join(self.f.yields, t)
        return ANY

    def ex_Slice(self, e, of=None):
        for x in (e.lower, e.upper, e.step):
            if x is not None:
                t = self.ev(x)
                if of is not None and t is not ANY and all(
                        isinstance(m, P) and m.name == "float" if of is ANY else isinstance(m, (P, Seq, Map, Tup)) and not (
                            isinstance(m, P) and m.name in ("int", "bool", "None")) for m in members(t)):
                    self.report("E0201", f"a slice needs whole numbers, got {show(t)}", x)
        return ANY

    def ex_Subscript(self, e):
        obj = self.ev(e.value)
        grid = getattr(e.value, "attr", getattr(e.value, "id", "")) in ("mgrid", "ogrid", "r_", "c_", "s_")       # np.mgrid[0:1:5j]
        k = ANY if grid else self.ev(e.slice) if not isinstance(e.slice, ast.Slice) else self.ex_Slice(
            e.slice, obj if all(isinstance(m, (P, Seq, Tup)) for m in members(obj)) or obj is ANY and getattr(e.value, "attr", "") not in (
                "loc", "IndexSlice") else None)
        out, fails = None, []
        for m in members(obj):
            if isinstance(m, Inst) and self.tuple_of(m.cls):
                m = self.as_tuple(m)
            try:
                out = self.join(out, self.item(m, k, e))
                fails.append(None)
            except Wrong as w:
                fails.append(w)
        if all(fails):
            return self.wrong(fails[0], e)
        return out if out is not None else ANY

    def index(self, obj, k) -> None:
        if k is not ANY and all(isinstance(m, (P, Seq, Map, Tup)) and not (isinstance(m, P) and m.name in ("int", "bool"))
                                for m in members(k)):
            raise Wrong("E0201", f"{article(obj)} is indexed by an int, not {article(k)}")

    def item(self, obj, k, e):
        if hasattr(obj, "sig"):
            return self.torch.index(obj, e)
        cut = isinstance(e.slice, ast.Slice)
        if isinstance(obj, P):
            if obj.name not in ("str", "bytes"):
                raise Wrong("E0201", f"{article(obj)} has no items: `{trees.text(e)[:40]}`")
            if not cut:
                self.index(obj, k)
            return STR if obj.name == "str" else ANY
        if isinstance(obj, Tup):
            n = len(obj.items)
            if cut:
                if all(x is None or isinstance(x, ast.Constant) or isinstance(x, ast.UnaryOp) and isinstance(x.operand, ast.Constant)
                       for x in (e.slice.lower, e.slice.upper, e.slice.step)):
                    try:
                        lo, hi, st = (None if x is None else ast.literal_eval(x) for x in (e.slice.lower, e.slice.upper, e.slice.step))
                        return Tup(obj.items[lo:hi:st])
                    except (TypeError, ValueError):
                        pass
                return self.make(e, Seq, "tuple", self.item_kind(obj, e))
            self.index(obj, k)
            if isinstance(k, P) and isinstance(k.val, int):
                if not -n <= k.val < n and self.trying:
                    return ANY
                if not -n <= k.val < n:
                    raise Wrong("E0301", f"index {k.val} is out of range: {show(obj)} has {n} item(s)")
                return obj.items[k.val]
            return self.item_kind(obj, e)
        if isinstance(obj, Seq):
            if obj.kind in ("set", "frozenset", "iter", "view"):
                raise Wrong("E0201", f"{article(obj)} has no order: it cannot be indexed", "list(...) makes a list of it")
            if cut:
                return self.make(e, Seq, obj.kind if obj.kind != "deque" else "list", obj.elem)
            self.index(obj, k)
            if k is ANY and self.slices:
                return ANY
            return INT if obj.kind == "range" else self.plain(obj.elem) if obj.elem is not None else ANY
        if isinstance(obj, Map):
            if cut:
                raise Wrong("E0201", "a dict cannot be sliced")
            self.hashable(k)
            if obj.kind in ("dict", "OrderedDict") and self.never(k, obj.key):
                raise Wrong("E0201", f"the keys of this dict are {show(obj.key)}, never {show(k)}")
            if obj.kind == "defaultdict" and not cut:
                obj.key = self.wider(obj.key, k)
            if obj.kind == "Counter":
                return INT
            if obj.kind == "defaultdict" and obj.default is not None:
                return self.join(obj.val, obj.default)
            if written(k) and isinstance(k.val, str) and k.val not in obj.at and obj.at and obj.rest is None and (
                    not self.trying and obj.kind == "dict" and k.val in self.only_read):
                raise Wrong("E0301", f"this dict has no key {k.val!r}", near(k.val, [x for x in obj.at if isinstance(x, str)]))
            return self.under(obj, k)
        if isinstance(obj, (Func, Bound, Mod)):
            raise Wrong("E0201", f"{show(obj)} has no items: `{trees.text(e)[:40]}`",
                        "call it: f(...)" if not isinstance(obj, Mod) else None)
        if isinstance(obj, XI) and obj.cls in CHECKED and not hasattr(obj.cls, "__getitem__"):
            raise Wrong("E0201", f"{article(obj)} has no items: `{trees.text(e)[:40]}`", "`await` it" if obj.cls is CORO else None)
        if isinstance(obj, Inst) and not obj.cls.vague():
            if obj.cls.find("__getitem__") is None:
                raise Wrong("E0201", f"{article(obj)} has no items: `{trees.text(e)[:40]}`")
            return self.method(obj, "__getitem__", [k], e)
        return ANY

    def never(self, k, key) -> bool:
        """Can `k` not be one of the keys, which are `key`?"""
        if key is None or k is None:
            return False
        have, want = set(map(self.group, members(key))), set(map(self.group, members(k)))
        return not have & want and "?" not in have | want and want != {"None"}

    def group(self, t):
        if isinstance(t, P):
            return "num" if t.name in ("int", "float", "bool", "complex") else t.name
        return "tuple" if isinstance(t, Tup) else "?"

    # ---- attributes
    def ex_Attribute(self, e):
        obj = self.ev(e.value)
        if isinstance(e.value, ast.Name) and e.value.id == "super" and isinstance(obj, Ext) and obj.obj is super:
            return self.wrong(Wrong("E0201", f"`super.{e.attr}`", f"super().{e.attr}"), e)
        out, fails = None, []
        for m in members(obj):
            try:
                out = self.join(out, self.attr(m, e.attr, e))
                fails.append(None)
            except Wrong as w:
                fails.append(w)
        if all(fails):
            return self.wrong(fails[0], e)
        return out if out is not None else ANY

    def attr(self, t, name, node):
        if hasattr(t, "sig"):
            return self.torch.attr(t, name, node)
        if isinstance(t, (P, Seq, Map, Tup)):
            py = type(SAMPLES[t.name]) if isinstance(t, P) else tuple if isinstance(t, Tup) else PY[t.kind]
            if py is range and name in ("start", "stop", "step"):
                return INT
            if not hasattr(py, name) and not (isinstance(t, Seq) and t.kind == "iter" and hasattr(GENERATOR, name)):
                raise Wrong("E0101", f"{article(t)} has no `{name}`", near(name, dir(py)))
            return Bound(t, name) if callable(getattr(py, name, len)) else ANY
        if self.loose_held and isinstance(t, (Inst, Cls)):
            got = t.cls.find(name) if isinstance(t, Inst) else t.find(name)
            if self.unlike or not isinstance(got, Func):
                return ANY
        if isinstance(t, Inst):
            return self.attr_of(t, name, node)
        if isinstance(t, Cls):
            got = t.find(name)
            if got is not None:
                if t.enum and not isinstance(got, Func):
                    return ANY if t.mixed else Inst(t)
                if isinstance(got, Func) and got.how == "class":
                    return got.bind(t)
                return got
            if t.vague() or hasattr(type, name) or hasattr(object, name) or name in self.stored or t.error or t.fields is not None or any(
                    name in k.attrs and t in k.mro() for k in self.classes):
                return ANY
            if t.enum and (name.startswith("_") or any(isinstance(b, Ext) and hasattr(b.obj, name) for c in t.mro() for b in c.bases)) or self.tuple_of(t) or name == "register":
                return ANY
            raise Wrong("E0101", f"class `{t.name}` has no `{name}`", near(name, [k for c in t.mro() for k in c.attrs]))
        if isinstance(t, Mod):
            if hasattr(t.mod, name):
                if t.mod is sys and name == "argv":
                    return Seq("list", STR)
                if t.mod is sys and name in ("stdout", "stderr", "stdin"):
                    if name in self.stored:
                        return ANY
                    import io
                    return XI(io.TextIOWrapper)
                return wrap(getattr(t.mod, name))
            if hasattr(t.mod, "__path__") and (name.startswith("_") or importlib.util.find_spec(f"{t.mod.__name__}.{name}") is not None):
                return ANY
            exact = EXACT.get(t.mod.__name__)
            if name[:1] == "_" or exact is not None and exact.match(name) or exact is None and t.mod.__name__.split(".")[0] in SYSTEM and (SOME.match(name) or not near(name, dir(t.mod), 0.85)):
                return ANY                   # another system may have it
            raise Wrong("E0101", f"module `{t.mod.__name__}` has no `{name}`", near(name, dir(t.mod)))
        if isinstance(t, Ext):
            if isinstance(t.obj, type):
                if hasattr(t.obj, name):
                    return wrap(getattr(t.obj, name))
                if t.obj.__module__ in sys.stdlib_module_names or t.obj.__module__ == "builtins":
                    raise Wrong("E0101", f"`{t.obj.__name__}` has no `{name}`", near(name, dir(t.obj)))
            return ANY
        if isinstance(t, XI):
            if t.cls.__name__ == "DictReader" and name in ("line_num", "reader", "restkey", "restval", "dialect"):
                return ANY
            if t.cls in CHECKED and not hasattr(XSAMPLE.get(t.cls, t.cls), name):
                if name in self.stored or name in WITH.get(t.cls, ()):
                    return ANY
                raise Wrong("E0101", f"{article(t)} has no `{name}`", f"await {trees.text(node.value)}" if t.cls is CORO else near(name, dir(t.cls)))
            if t.cls in XSAMPLE:
                v = getattr(XSAMPLE[t.cls], name)
                if not callable(v):
                    got = self.type_of(v, node)
                    if isinstance(got, Tup):            # (as many items as the sample has)
                        kind = None
                        for x in got.items:
                            kind = self.join(kind, x)
                        return self.make(node, Seq, "tuple", kind)
                    return ANY if isinstance(v, (list, tuple)) and not v else got
            return Bound(t, name) if t.cls in CHECKED and callable(getattr(t.cls, name, None)) else ANY
        if isinstance(t, Sup):
            for c in t.cls.mro()[1:]:
                got = c.attrs.get(name)
                if isinstance(got, Func):
                    if got.how == "property":
                        return self.call(got.bind(t.me), [], {}, node)
                    return got.bind(t.me) if got.how != "static" else got
            if t.cls.vague() or hasattr(object, name) or any(isinstance(b, Ext) for c in t.cls.mro() for b in c.bases):
                return ANY
            fix = near(name, [k for c in t.cls.mro()[1:] for k in c.attrs])
            if fix:
                raise Wrong("E0101", f"the base classes of `{t.cls.name}` have no `{name}`", fix)
            return ANY
        return ANY

    def attr_of(self, t, name, node):
        c = t.cls
        got = c.find(name)
        if any(name in k.attrs and k is not c and c in k.mro() for k in self.classes):
            return ANY                       # the object may be of a class made from this one
        if isinstance(got, Func):
            if got.how == "property":
                return self.call(got.bind(t), [], {}, node)
            return got if got.how == "static" else got.bind(c if got.how == "class" else t)
        if any(isinstance(m, (Func, Ext)) for m in members(got)):
            return ANY
        out = got
        for k in c.mro():
            if name in k.held:
                out = self.join(out, k.held[name])
        if out is not None:
            return ANY if only_none(out) else out
        if c.vague() or hasattr(object, name) or self.tuple_of(c) and hasattr(NT, name):
            return ANY
        if any(k is None or any(k == x.name for x in (*c.mro(), *(y for y in self.classes if c in y.mro()))) for k in self.stored_by.get(name, ())):
            return ANY
        if c.fields is not None and any(name == k for k, _ in c.fields):
            return ANY
        if any(isinstance(b, Ext) and outside_has(b.obj, name) for k in c.mro() for b in k.bases) or c.enum and name in ("name", "value"):
            return ANY
        if c.error and name in dir(Exception):
            return ANY
        if not c.created:
            return ANY                       # a part of a class made somewhere else
        raise Wrong("E0101", f"class `{c.name}` has no `{name}`", near(name, [x for k in c.mro() for x in (*k.attrs, *k.held)]))

    def method(self, t, name, args, node):
        f = t.cls.find(name)
        return self.call(f.bind(t), args, {}, node) if isinstance(f, Func) else ANY

    # ---- calls
    def ex_Call(self, e):
        fn = self.ev(e.func)
        args, kw, sure = [], {}, True
        for a in e.args:
            if isinstance(a, ast.Starred):
                t = self.ev(a.value)
                if isinstance(t, Tup):
                    args += t.items
                else:
                    self.items_of(t, a)
                    sure = False
            else:
                args.append(self.ev(a))
        for k in e.keywords:
            t = self.ev(k.value)
            if k.arg is None:
                sure = False
                self.escape(t)
            else:
                kw[k.arg] = t
        if isinstance(e.func, ast.Name) and e.func.id == "super" and isinstance(fn, Ext) and not args and self.f.cls is not None:
            return Sup(self.f.cls, self.f.me or ANY)
        if sure and (w := self.odd(e, fn, args)):
            return self.wrong(w, e)
        out, fails, bad = None, [], []
        for m in members(fn):
            try:
                if not sure and not isinstance(m, (P, Seq, Map, Tup)):
                    for t in (*args, *kw.values()):
                        self.escape(t)
                    out = self.join(out, self.vague_call(m, e))
                else:
                    # one function of several: which of them gets these values is not known
                    missed = self.missed
                    with self.unheard() if isinstance(fn, Un) and isinstance(m, Func) and m.me is None else contextlib.nullcontext():
                        out = self.join(out, self.call(m, args, kw, e))
                    bad.append(self.missed > missed)
                fails.append(None)
            except Wrong as w:
                fails.append(w)
        if all(fails):
            return self.wrong(fails[0], e)
        if isinstance(fn, Un) and len(bad) == len(fails) and all(bad):       # each of them fails with these
            self.call(fn.items[0], args, kw, e)
        return out if out is not None else ANY

    def odd(self, e, fn, args):
        """A call that fails whatever its values are, though what they are is not known."""
        name, first = getattr(e.func, "attr", ""), e.args[0] if e.args else None
        if fn is ANY and name and self.stdlib and name not in self.named:
            if name in ("append", "extend", "appendleft", "insert", "startswith", "endswith", "setdefault") and not e.args and not e.keywords:
                return Wrong("E0202", f"`.{name}()` needs an argument")
            if name in ("split", "rsplit", "strip", "lstrip", "rstrip", "startswith", "endswith", "partition", "rpartition") and isinstance(
                    first, ast.Constant) and type(first.value) in (int, float):
                return Wrong("E0201", f"`.{name}({first.value})`: the argument should be a text")
        if isinstance(fn, Ext) and fn.obj is isinstance and len(args) == 2 and isinstance(args[0], Ext) and args[0].obj in (
                int, str, float, bool, list, dict, tuple, set) and isinstance(e.args[1], ast.Name) and args[1] is ANY:
            return Wrong("E0202", f"`{trees.text(e)}`: first the value, then the type", f"isinstance({e.args[1].id}, {e.args[0].id})")
        return None

    def vague_call(self, f, e):
        """A call with `*args`: which arguments it passes is not known."""
        if isinstance(f, Func):
            a = f.node.args
            self.escape_all(self.call_func(f, [ANY] * (len(a.posonlyargs) + len(a.args) - (f.me is not None)), {}, e, free=True))
        if isinstance(f, Cls):
            for c in f.mro():
                for k, _ in c.fields or ():
                    for x in f.mro():
                        x.held[k] = self.wider(x.held.get(k), ANY)
        return ANY if not isinstance(f, Cls) else Inst(f) if not f.vague() else ANY

    def escape_all(self, t):
        self.escape(t)

    def call(self, f, args, kw, e):
        if f is ANY or f is None:
            for t in (*args, *kw.values()):
                self.unknown(t)
            return ANY
        if isinstance(f, Func):
            return self.call_func(f, args, kw, e)
        if isinstance(f, Cls):
            return self.create(f, args, kw, e)
        if isinstance(f, Bound):
            return self.builtin_method(f.obj, f.name, args, kw, e)
        if isinstance(f, Ext):
            return self.call_ext(f.obj, args, kw, e)
        if hasattr(f, "sig"):
            return self.torch.model_out(self.torch.call_object(f, args, kw), e)
        if isinstance(f, Inst) and self.torch is not None and not f.cls.vague() and f.cls.find("__call__") is None and \
                any(isinstance(b, Ext) and b.obj is self.torch.nn.Module for c in f.cls.mro() for b in c.bases):
            go = f.cls.find("forward")
            if go is None:
                raise Wrong("E0202", f"the model `{f.cls.name}` has no `forward`")
            return self.torch.model_out(self.call(go.bind(f), args, kw, e), e) if isinstance(go, Func) else ANY
        if isinstance(f, Inst) and (f.cls.vague() or f.cls.find("__call__") is not None):
            return self.method(f, "__call__", args, e) if not kw else ANY
        if isinstance(f, (XI, Sup)):
            return ANY
        raise Wrong("E0201", f"{article(f)} cannot be called", None)

    def unknown(self, t) -> None:
        """A value goes where this program is not followed."""
        self.escape(t)
        for m in members(t):
            if isinstance(m, Func):
                self.try_call(m, None)
            elif isinstance(m, Inst):
                for c in m.cls.mro():
                    for k in c.held:
                        c.held[k] = self.wider(c.held[k], ANY)

    def try_call(self, f, args):
        """What a function gives when somebody else calls it; nothing is reported about the call itself."""
        if isinstance(f, Func):
            a = f.node.args
            n = len(a.posonlyargs) + len(a.args) - (f.me is not None)
            if args is None or len(args) != n:
                args = [ANY] * n
            try:
                return self.call_func(f, args, {}, f.node, free=True)
            except Wrong:
                return ANY
        if f is ANY or f is None:
            return ANY
        if args is None:
            return ANY
        try:
            return self.call(f, args, {}, None)
        except Wrong as w:
            raise w

    def call_func(self, f, args, kw, e, free=False):
        if f.abstract:
            return ANY
        if f.hashes and not free:
            for t in (*args, *kw.values()):
                if t is not ANY and all(isinstance(m, Map) and m.kind != "frozenset" or isinstance(m, Seq) and m.kind in ("list", "set", "deque") for m in members(t)):
                    raise Wrong("E0201", f"`{f.name}` keeps what it was given: {article(t)} is not hashable", "tuple(x)" if isinstance(t, Seq) else None)
        a = f.node.args
        pos = [x.arg for x in (*a.posonlyargs, *a.args)]
        only = [x.arg for x in a.kwonlyargs]
        args = list(args) if f.me is None or f.how == "static" else [f.me, *args]
        what = f"`{f.name}`"
        mine = int(f.me is not None and f.how != "static")
        if not free:
            if len(args) > len(pos) and a.vararg is None:
                raise Wrong("E0202", f"{what} takes {len(pos) - mine} argument(s), got {len(args) - mine}")
            given = set(pos[:len(args)])
            for k in kw:
                if k not in pos + only and a.kwarg is None:
                    raise Wrong("E0202", f"{what} has no parameter `{k}`", near(k, pos + only))
                if k in given:
                    raise Wrong("E0202", f"{what} gets `{k}` twice")
            missing = [x for x in pos[mine:] + only if x not in given and x not in kw and x not in f.defaults]
            if missing:
                raise Wrong("E0202", f"{what} needs `{missing[0]}`")
        env = dict(zip(pos, args))
        for x in pos + only:
            if x not in env:
                env[x] = ANY if free else kw.get(x, f.defaults.get(x, ANY))
        sizes = self.torch is not None and f.name == "__init__" and isinstance(f.cls, Cls) and self.torch.makes_module(f.cls)
        for x in env:
            if not (isinstance(env[x], P) and (env[x].name == "bool" or sizes)):      # (the sizes of a model's layers)
                env[x] = self.loosen(env[x])
        if a.vararg:
            elem = None
            for t in args[len(pos):]:
                elem = self.join(elem, t)
            env[a.vararg.arg] = Seq("tuple", ANY if free else elem)
        if a.kwarg:
            env[a.kwarg.arg] = Map("dict", STR, ANY)
        return self.follow(f, env, pos)

    def follow(self, f, env, pos):
        key = (id(f.node), id(f.scope), self.volume(), *(self.key(env[x]) if not isinstance(env[x], (Seq, Map)) or x in pos else show(env[x])
                                                 for x in env))
        if key in self.active or self.depth > 30:
            if key not in self.active or isinstance(f.node, ast.Lambda):
                return ANY
            if self.rounds_of is None:
                raise Again(key)
            t = self.gives.get((*key[:2], *key[3:]))
            if t is None and self.looking:
                raise Bottom
            return ANY if t is None else t
        done = self.memo.get(key)
        if done is not None and done[0] == self.epoch and (done[3] is None or self.looking and done[3] is self.gives):
            if done[1] is None:
                raise Bottom
            self.gone = done[2]
            return done[1]
        if not self.quiet:
            self.seen.add(id(f.node))
        if self.rounds_of is not None:
            return self.look(f, env, key)
        state = self.state()
        try:
            return self.look(f, env, key)
        except Again as a:
            if a.key != key:
                raise
            self.back(state)
        return self.rounds(f, env, key)

    def rounds(self, f, env, key):
        """A function that calls itself: first what it gives without that, then with what it gave, until it gives no more."""
        self.rounds_of, self.looking, kept = key, True, self.sure
        self.quiet += 1
        self.passes += 1
        self.sure = None
        quiet = (*key[:2], self.volume(), *key[3:])
        try:
            for _ in range(6):
                self.moved, epoch = False, self.epoch
                self.gives = dict(self.gives)        # (what was remembered in the last round does not count any more)
                try:
                    self.look(f, env, quiet)
                except Bottom:
                    pass
                if not self.moved and epoch == self.epoch:
                    break
            else:
                if self.moved:
                    self.gives = dict.fromkeys(self.gives, ANY)
            self.looking = False
            self.quiet -= 1
            self.passes -= 1
            self.sure = kept
            return self.look(f, env, key)
        finally:
            self.rounds_of, self.looking, self.gives = None, False, {}

    def look(self, f, env, key):
        node = f.node
        if id(node) not in self.locals_of:
            self.locals_of[id(node)] = self.names_in(node) if not isinstance(node, ast.Lambda) else frozenset()
        fr = Frame(f.scope, "function", self.locals_of[id(node)] | set(env))
        fr.node = node
        fr.vars, fr.all = dict(env), dict(env)
        fr.alone = not has_inner(node)
        fr.cls = f.cls
        fr.me = f.me
        outer, self.f = self.f, fr
        sure, gone = self.sure, False
        if self.can():
            self.sure = self.quiet
        self.active[key] = True
        self.depth += 1
        try:
            if isinstance(node, ast.Lambda):
                out = self.ev(node.body)
            else:
                self.block(node.body)
                gen = has_yield(node)
                if self.looking and not gen and not fr.alive and fr.returns is None and not isinstance(node, ast.AsyncFunctionDef):
                    self.memo[key] = self.epoch, None, False, self.gives
                    raise Bottom
                if gen:
                    out = self.make(node, Seq, "iter", fr.yields)
                else:
                    out = fr.returns if not fr.alive else self.join(fr.returns, NONE)
                    if bare(node) or self.implicit and gives(node.body):
                        out = ANY
                    if out is None:
                        out, gone = ANY, True        # it never returns
                if isinstance(node, ast.AsyncFunctionDef):
                    out = ANY if gen else XI(CORO)
        finally:
            self.f = outer
            self.depth -= 1
            self.sure = sure
            del self.active[key]
        self.memo[key] = (self.epoch, out, gone, self.gives if self.looking else None)
        self.gone = gone
        if self.looking:
            at = (*key[:2], *key[3:])
            old = self.gives.get(at)
            new = out if old is None else self.join(old, out)
            if old is None or self.key(old) != self.key(new):
                self.gives[at], self.moved = new, True
        return out

    def create(self, c, args, kw, e):
        c.created = True
        if not c.vague() and isinstance(e, ast.Call) and trees.text(e.func).endswith(c.name) and any(isinstance(b, Ext) and getattr(b.obj, "__name__", "") == "ABC" for k in c.mro() for b in k.bases):
            for n in dict.fromkeys(n for k in c.mro() for n in k.attrs):
                if isinstance(f := c.find(n), Func) and f.abstract:
                    raise Wrong("E0202", f"`{c.name}` cannot be made: its `{n}` is abstract")
        if c.vague():
            for t in (*args, *kw.values()):
                self.escape(t)
            return Inst(c)
        if c.enum:
            return ANY if c.mixed else Inst(c)
        init, new = c.find("__init__"), c.find("__new__")
        me = Inst(c)
        if isinstance(new, Func):
            try:
                self.call_func(new.bind(c), args, kw, e)
            except Wrong as w:
                w.msg = w.msg.replace("`__new__`", f"`{c.name}`")
                raise
            for k in c.mro():
                for n, _ in k.fields or ():
                    c.held[n] = ANY
            if isinstance(init, Func):
                self.call_func(init.bind(me), args, kw, e)
        elif isinstance(init, Func):
            try:
                self.call_func(init.bind(me), args, kw, e)
            except Wrong as w:
                w.msg = w.msg.replace("`__init__`", f"`{c.name}`")
                raise
        elif any(k.fields is not None for k in c.mro()):
            fields = next(k.fields for k in c.mro() if k.fields is not None)
            names = [k for k, _ in fields]
            if len(args) > len(names):
                raise Wrong("E0202", f"`{c.name}` takes {len(names)} argument(s), got {len(args)}")
            for k in kw:
                if k not in names:
                    raise Wrong("E0202", f"`{c.name}` has no field `{k}`", near(k, names))
            got = {**dict(zip(names, args)), **kw}
            for k, has in fields:
                if k not in got and not has:
                    raise Wrong("E0202", f"`{c.name}` needs `{k}`")
                c.held[k] = self.wider(c.held.get(k), got[k] if k in got else next((b.defaults[k] for b in c.mro() if k in b.defaults), ANY))
            post = c.find("__post_init__")
            if isinstance(post, Func):
                self.call_func(post.bind(me), [], {}, e)
        elif new is None and init is None and (args or kw) and not c.error:
            raise Wrong("E0202", f"`{c.name}` takes no arguments, got {len(args) + len(kw)}")
        return me

    def builtin_method(self, t, name, args, kw, e):
        kind = t.name if isinstance(t, P) else "tuple" if isinstance(t, Tup) else t.cls.__name__ if isinstance(t, XI) else getattr(
            t, "kind", None)
        if hasattr(t, "sig"):
            return self.torch.method(t, name, args, kw, e)
        if isinstance(t, XI) and t.cls in TEXT_FILE and name in (("write", "writelines") if t.cls is TEXT_FILE[0] else ("read", "readline", "readlines")):
            raise Wrong("E0201", f"`.{name}()`: the file is open for {'reading' if t.cls is TEXT_FILE[0] else 'writing'}",
                        'open(path, "w")' if t.cls is TEXT_FILE[0] else "open(path)")
        if isinstance(t, XI) and t.cls is io.BufferedWriter and name == "write" and args and isinstance(args[0], P) and args[0].name == "str":
            raise Wrong("E0201", "`.write()`: the file is open for bytes, not for a str", 'open(path, "w")')
        if isinstance(t, XI) and name == "execute" and len(args) == 2 and (t.cls, name) in RESULTS and isinstance(args[1], P) and args[1].name != "None":
            raise Wrong("E0201", f"`.execute(sql, values)`: the values are a tuple, not {show(args[1])}", "(x,)")
        if isinstance(t, XI) and args and all(isinstance(m, P) and m.name == "str" for m in members(args[0])) and (
                t.cls is io.BytesIO and name == "write" or name == "update" and t.cls.__module__ in ("_hashlib", "_sha2", "_md5", "_sha1")):
            raise Wrong("E0201", f"`.{name}()` needs bytes, got str", "x.encode()")
        for f in (*args, *kw.values()):
            for m in members(f):
                if isinstance(m, Func) and name != "sort":
                    self.try_call(m, None)
        if isinstance(t, P):
            return self.text_method(t, name, args, kw, e)
        lim = METHOD_ARGS.get(kind, {}).get(name)
        if lim is not None and not kw and not lim[0] <= len(args) <= lim[1]:
            n = f"{lim[0]}" if lim[0] == lim[1] else f"{lim[0]} to {lim[1]}"
            raise Wrong("E0202", f"`.{name}()` of a {kind} takes {n} argument(s), got {len(args)}")
        if isinstance(t, Tup):
            return INT if name in ("index", "count") else ANY
        if isinstance(t, Seq):
            return self.seq_method(t, kind, name, args, kw, e)
        if isinstance(t, Map):
            return self.map_method(t, kind, name, args, kw, e)
        if isinstance(t, XI):
            try:
                m = getattr(t.cls, name)
                if not fits(m, (t, *args), kw):
                    signature(m).bind(t, *args, **kw)
            except TypeError as ex:
                raise Wrong("E0202", f"`.{name}()`: {ex}") from None
            except (ValueError, AttributeError):
                pass
        if isinstance(t, XI) and t.cls.__name__ in ("TextIOWrapper", "StringIO"):
            if name in ("read", "readline", "getvalue"):
                return STR
            if name == "readlines":
                return self.make(e, Seq, "list", STR)
            if name == "write" and len(args) == 1 and args[0] is not ANY and not any(
                    not isinstance(m, (P, Seq, Map, Tup)) or isinstance(m, P) and m.name == "str" for m in members(args[0])):
                raise Wrong("E0201", f"`.write()` needs a str, got {show(args[0])}", "str(x) or an f-string")
        if isinstance(t, XI) and t.cls is re.Pattern:
            got = {"sub": STR, "match": self.maybe_match(), "search": self.maybe_match(), "fullmatch": self.maybe_match()}.get(name)
            return got or (self.make(e, Seq, "iter", XI(re.Match)) if name == "finditer" else ANY)
        if isinstance(t, XI) and t.cls is re.Match:
            if name == "group" and len(args) < 2 and self.texts():
                return STR               # (or None: then nobody knows)
            if name == "groups" and not args and self.texts():
                return self.make(e, Seq, "tuple", STR)
            return INT if name in ("start", "end") else ANY
        if isinstance(t, XI) and t.cls in XSAMPLE:
            if isinstance(XSAMPLE[t.cls], XSAMPLE_PATH):
                if name == "open":
                    c = file_class("r" if not args and "mode" not in kw else args[0].val if args and isinstance(args[0], P) else None)
                    return XI(c) if c else ANY
                return {"read_text": STR, "exists": BOOL, "is_file": BOOL, "is_dir": BOOL, "mkdir": NONE, "with_suffix": t,
                        "joinpath": t, "with_name": t, "resolve": t}.get(name, ANY)
            return self.by_sample(getattr(XSAMPLE[t.cls], name), f".{name}", args, kw, e)
        for x in args:
            self.escape(x)
        return XI(RESULTS[t.cls, name]) if isinstance(t, XI) and (t.cls, name) in RESULTS else ANY

    def texts(self) -> bool:
        """Is every text of the program a str, and no group of a pattern one that may be missing?"""
        if self.plain_texts is None:
            self.plain_texts = not any(isinstance(n, ast.Constant) and (isinstance(n.value, bytes) or isinstance(n.value, str) and (
                ")?" in n.value or ")*" in n.value or "){0" in n.value or ")|" in n.value or "|(" in n.value)) for n in trees.walk(self.tree))
        return self.plain_texts

    def maybe_match(self):
        return Un((NONE, XI(re.Match)))

    def seq_method(self, t, kind, name, args, kw, e):
        if name not in ("index", "count", "copy"):
            kept = t.size
            self.changed(t)
            if name in ("sort", "reverse"):
                t.size = kept
        if name in ("append", "add", "appendleft"):
            if kind == "set":
                self.hashable(args[0])
            self.put(t, args[0])
            return NONE
        if name in ("extend", "extendleft", "update"):
            for a in args:
                self.put(t, self.items_of(a, e))
            return NONE
        if name == "insert":
            self.put(t, args[1])
            return NONE
        if name in ("pop", "popleft"):
            if kind == "list" and args:
                self.index(t, args[0])
            return t.elem if t.elem is not None else ANY
        if name == "sort":
            if args:
                raise Wrong("E0202", "`.sort()` takes `key=` and `reverse=` by name")
            self.by_key(kw.get("key"), t.elem)
            if "key" not in kw:
                self.ordered(t.elem)
            return NONE
        if name in ("index", "count"):
            return INT
        if name in ("copy", "union", "intersection", "difference", "symmetric_difference"):
            out = self.make(e, Seq, kind, t.elem)
            if name in ("union", "symmetric_difference"):
                for a in args:
                    self.put(out, self.items_of(a, e))
            return out
        if name in ("remove", "reverse", "clear", "discard", "rotate", "difference_update", "intersection_update"):
            return NONE
        if name in ("issubset", "issuperset", "isdisjoint"):
            return BOOL
        return ANY

    def map_method(self, t, kind, name, args, kw, e):
        if name in ("get", "setdefault", "pop", "__getitem__") and args:
            self.hashable(args[0])
            if name in ("get", "pop") and kind in ("dict", "OrderedDict", "Counter") and self.never(args[0], t.key):
                raise Wrong("E0201", f"the keys of this dict are {show(t.key)}, never {show(args[0])}")
        val = self.under(t, args[0]) if args else t.val if t.val is not None else ANY
        if name == "get":
            if t.val is None:                # d = {}: nothing has been put into it so far
                return NONE if len(args) < 2 and not kw and getattr(t, "home", None) is self.f else ANY
            return self.join(val, args[1] if len(args) > 1 else NONE)
        if name == "setdefault":
            d = args[1] if len(args) > 1 else NONE
            self.put_item(t, args[0], d)
            return self.under(t, args[0])
        if name == "pop":
            return val if len(args) < 2 or t.val is None else self.join(val, args[1])
        if name == "items":
            out = self.make(e, Seq, "view")
            if t.key is not None:
                self.put(out, Tup((t.key, t.val)))
            return out
        if name in ("keys", "elements"):
            return self.make(e, Seq, "view" if name == "keys" else "iter", t.key)
        if name == "values":
            return self.make(e, Seq, "view", t.val)
        if name == "popitem":
            return Tup((t.key or ANY, val))
        if name == "most_common":
            return self.make(e, Seq, "list", Tup((t.key or ANY, INT)))
        if name == "copy":
            self.put_all(out := self.make(e, Map, kind), t)
            return out
        if name in ("update", "subtract"):
            for a in args:
                for m in members(a):
                    if isinstance(m, Map):
                        self.put_all(t, m)
                    elif kind == "Counter":
                        self.put_item(t, self.items_of(m, e), INT)
                    else:
                        self.escape(t)
            for k, v in kw.items():
                self.put_item(t, P("str", k), v)
            return NONE
        if name in ("clear", "move_to_end"):
            return NONE
        return ANY

    def text_method(self, t, name, args, kw, e):
        if name == "join" and t.name == "str" and len(args) == 1 and not kw:
            fails = []
            for m in members(args[0]):
                try:
                    elem = self.item_kind(m, e)
                    bad = [x for x in members(elem) if isinstance(x, (P, Seq, Map, Tup, Inst)) and not (
                        isinstance(x, P) and x.name == "str")]
                    if len(bad) == len(members(elem)) or any(isinstance(x, P) and x.name in ("int", "float") for x in bad):
                        raise Wrong("E0201", f"`.join()` needs strs, got {show(m)}", "str(x) for x in ...")
                    fails.append(None)
                except Wrong as w:
                    fails.append(w)
            if all(fails):
                raise fails[0]
            return STR
        if name in ("format", "format_map"):
            if name == "format" and t.name == "str" and isinstance(t.val, str):
                try:
                    t.val.format(*[Anything()] * len(args), **{k: Anything() for k in kw})
                except IndexError:
                    raise Wrong("E0202", f"`.format()` got {len(args)} value(s), too few for {t.val!r}") from None
                except KeyError as ex:
                    raise Wrong("E0202", f"`.format()` needs `{ex.args[0]}=`") from None
                except Exception:
                    pass
            return STR
        out, bad, known = None, None, False
        try:
            lists = [[sample(m) for m in members(a)] for a in args]
            if any(len(x) > 1 for x in lists):
                raise NoSample
            given = {k: sample(v) for k, v in kw.items()}
            known = True
        except NoSample:
            pass
        if known:
            base = sample(t)
            if t.val is ...:
                base = {"str": "a", "bytes": b"a"}.get(t.name, base)
            try:
                got = getattr(base, name)(*[x[0] for x in lists], **given)
                out = self.type_of(got, e)
            except TypeError as ex:
                bad = str(ex)
            except Exception:
                out = None
        if bad is not None:
            what = "E0202" if "argument" in bad and ("takes" in bad or "expected" in bad and "at " in bad) else "E0201"
            raise Wrong(what, f"`{show(t)}.{name}(...)`: {bad}")
        if t.name == "str":
            if name in ("split", "rsplit", "splitlines"):
                return self.make(e, Seq, "list", STR)
            if name in ("partition", "rpartition"):
                return Tup((STR, STR, STR))
            return STR_GIVES.get(name, ANY)
        return out if out is not None else ANY

    def by_key(self, f, elem):
        """`key=f` of sorted, max, min."""
        if f is None or f is NONE:
            return ANY
        elem = elem if elem is not None else ANY
        out = None
        for m in members(f):
            out = self.join(out, self.try_call(m, [elem]) if isinstance(m, Func) else ANY)
        self.ordered(out)
        return out

    def ordered(self, t) -> None:
        """Can these be sorted?"""
        if t is None or t is ANY:
            return
        if isinstance(t, Un):
            t = self.without(t, "None")      # [None] * n, filled later
            if t is ANY:
                return
        kinds = {self.group(m) for m in members(t)}
        if len(kinds) > 1 and "?" not in kinds or kinds == {"None"}:
            raise Wrong("E0201", f"{show(t)} cannot be put in order")
        if all(isinstance(m, Map) for m in members(t)):
            raise Wrong("E0201", "dicts cannot be put in order", "key=lambda d: d[...]")
        if all(isinstance(m, Inst) and not m.cls.vague() and not m.cls.enum and m.cls.fields is None and not any(
                m.cls.find(f"__{x}__") for x in ("lt", "gt", "le", "ge")) for m in members(t)):
            raise Wrong("E0201", f"objects of {members(t)[0].cls.name} cannot be put in order", "key=lambda x: x....")

    # ---- functions of Python's own
    def call_ext(self, obj, args, kw, e):
        name = getattr(obj, "__name__", "")
        if self.torch is not None and "torch" in (getattr(obj, "__module__", None) or "torch") and not hasattr(builtins, name):
            got = self.torch.function(obj, args, kw, e)
            if got is not None:
                return got
        own = getattr(builtins, name, None) is obj
        of = getattr(obj, "__self__", None)
        if (own and name in ("int", "float") or getattr(obj, "__module__", "") == "datetime" and name in ("date", "datetime", "time") or
                getattr(of, "__module__", "") == "datetime" and name in ("strptime", "fromisoformat")) and not self.trying and \
                isinstance(e, ast.Call) and all(isinstance(x, ast.Constant) for x in (*e.args, *(k.value for k in e.keywords))):
            try:
                obj(*[x.value for x in e.args], **{k.arg: k.value.value for k in e.keywords})
            except ValueError as ex:
                raise Wrong("E0301", f"`{name}(...)`: {ex}") from None
            except Exception:
                pass
        if getattr(obj, "__module__", "") == "datetime" and name in ("date", "datetime", "time"):
            for t in args:
                if t is not ANY and all(isinstance(x, P) and x.name in ("str", "float", "None") for x in members(t)):
                    raise Wrong("E0201", f"`{name}(...)` takes whole numbers, got {show(t)}", "int(x)")
        try:
            if getattr(obj, "__module__", "") == "inspect":          # (its defaults look like none)
                pass
            elif not fits(obj, args, kw):
                signature(obj).bind(*args, **kw)
        except TypeError as ex:
            if obj not in (dict, Exception) and not (isinstance(obj, type) and issubclass(obj, BaseException)):
                raise Wrong("E0202", f"`{name}`: {ex}") from None
        except ValueError:
            words = KEYWORDS.get(f"{getattr(obj, '__module__', '')}.{name}")
            if words and not set(kw) <= set(words.split()):
                k = next(k for k in kw if k not in words.split())
                raise Wrong("E0202", f"`{name}` has no `{k}`", near(k, words.split())) from None
            if own and name == "type" and len(args) not in (1, 3):
                raise Wrong("E0202", "`type` takes 1 argument") from None
            if getattr(obj, "__qualname__", "") == "datetime.strptime" and len(args) + len(kw) != 2:
                raise Wrong("E0202", "`strptime` takes 2 arguments: the text, and how it is written") from None
        if own and name == "isinstance" and len(args) == 2 and all(isinstance(m, (P, Map)) or isinstance(m, Seq) and m.kind != "tuple" or isinstance(m, Inst) and not m.cls.vague()
                                                                   for m in members(args[1])):
            raise Wrong("E0201", f"`isinstance(x, T)` needs a class or a tuple of classes, got {show(args[1])}")
        full = f"{getattr(obj, '__module__', '')}.{name}"
        if kw and full in KEYWORDS and "cls" not in kw and (k := next((k for k in kw if k not in KEYWORDS[full].split()), None)):
            raise Wrong("E0202", f"`{name}` has no `{k}`", near(k, KEYWORDS[full].split()))
        if full in ("asyncio.runners.run", "asyncio.tasks.create_task") and args and isinstance(args[0], Func):
            raise Wrong("E0201", f"`{name}` needs a coroutine: call `{args[0].name}`", f"{name}({args[0].name}())")
        if full == "asyncio.tasks.gather" and args and isinstance(args[0], (Seq, Tup)):
            raise Wrong("E0201", "`gather` takes the coroutines one by one, not as a list", "gather(*xs)")
        if full == "datetime.now" and isinstance(of, type) or name == "now" and getattr(of, "__module__", "") == "datetime":
            if any(isinstance(x, P) and x.name == "str" for x in (*args, *kw.values())):
                raise Wrong("E0201", "`now(tz)` needs a time zone, got str", 'timezone.utc or ZoneInfo("...")')
        if full == "time.strftime" and len(args) == 2 and (isinstance(args[1], XI) or isinstance(args[1], P) and args[1].name != "str"):
            if isinstance(args[1], P) or args[1].cls.__name__ in ("datetime", "date"):
                raise Wrong("E0201", f"`time.strftime` needs a struct_time, got {show(args[1])}", "x.strftime(format)" if isinstance(args[1], XI) else
                            "time.strftime(format, time.localtime(x))")
        if name in ("map", "filter", "reduce") and len(args) > 1 and (own or name == "reduce") and all(
                isinstance(m, (P, Seq, Map, Tup)) and not only_none(m) for m in members(args[0])):
            raise Wrong("E0201", f"`{name}`: first the function, then what it works on")
        if name in ("Thread", "Process") and isinstance(e, ast.Call):
            if kw.get("target") is NONE and any(k.arg == "target" and isinstance(k.value, ast.Call) for k in e.keywords):
                raise Wrong("E0201", "`target=` gets what the call gives, which is None: it needs the function itself", "target=f, args=(x,)")
            if args and isinstance(args[0], (Func, Ext)):
                raise Wrong("E0201", f"`{name}`: the function is `target=`", f"{name}(target=f, args=(x,))")
        if own:
            m = getattr(self, "bi_" + name, None)
            if m is not None:
                return m(args, kw, e)
            if isinstance(obj, type) and issubclass(obj, BaseException):
                return ANY
        if name in ("ord", "chr", "abs", "round", "divmod", "hex", "bin", "oct", "pow") and own or getattr(obj, "__module__", "") in PURE_MODULES:
            return self.by_sample(obj, name, args, kw, e)
        mod = getattr(obj, "__module__", "") or ""
        m = getattr(self, f"lib_{mod.lstrip('_').replace('.', '_')}_{name}", None)
        if m is not None:
            return m(args, kw, e)
        if args and all(isinstance(m, P) and m.name == "str" for m in members(args[0])) and not isinstance(obj, type) and (
                f"{mod}.{name}" in NEEDS_BYTES or name.startswith("openssl_")):
            raise Wrong("E0201", f"`{name.removeprefix('openssl_')}` needs bytes, got str", "x.encode()")
        got = self.from_lib(obj, f"{'random' if type(getattr(obj, '__self__', None)).__name__ == 'Random' else PLACES.get(mod, mod)}.{name}", args, e)
        if got is not None:
            return got
        for t in (*args, *kw.values()):
            if mod.lstrip("_").split(".")[0] not in READS or not (isinstance(t, (Seq, Map)) and flat(t)):
                self.unknown(t)
        if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType)) and obj in RESULTS:
            return XI(RESULTS[obj])
        if isinstance(obj, type):
            if obj in XSAMPLE and obj is not XSAMPLE_PATH:
                self.by_sample(obj, name, args, kw, e)
            return XI(obj) if obj in CHECKED else ANY
        s = getattr(obj, "__self__", None)            # datetime.strptime
        if isinstance(s, type) and s in CHECKED and name in ("strptime", "now", "today", "fromisoformat", "fromtimestamp"):
            return XI(s)
        return ANY

    def from_lib(self, obj, name, args, e):
        if name in ("sys.exit", "os._exit") or obj in (exit, quit) if isinstance(obj, types.BuiltinFunctionType) or name.startswith("_sitebuiltins") else False:
            self.gone = True
            return ANY
        if name in ("random.choice", "random.sample", "random.choices") and args:
            if all(isinstance(m, Seq) and m.kind in ("set", "frozenset", "iter", "view") for m in members(args[0])):
                raise Wrong("E0201", f"`{name}` needs a list, got {show(args[0])}", f"{name}(list(x))")
            elem = self.filled(args[0], e)
            return (elem or ANY) if name == "random.choice" else self.make(e, Seq, "list", elem)
        if name.startswith("re.") and not self.trying and args and isinstance(args[0], P) and isinstance(args[0].val, str) and isinstance(
                e, ast.Call) and not e.keywords and len(args) <= {"re.compile": 1, "re.sub": 3, "re.escape": 0}.get(name, 2):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    re.compile(args[0].val)
                except (re.error, OverflowError) as ex:
                    raise Wrong("E0201", f"`{name}`: {ex}") from None
        if name == "re.findall" and args:
            p = args[0].val if isinstance(args[0], P) else None
            try:
                n = re.compile(p).groups if isinstance(p, str) else None
            except Exception:
                n = None
            return self.make(e, Seq, "list", ANY if n is None else STR if n < 2 else Tup([STR] * n))
        if name == "re.finditer":
            return self.make(e, Seq, "iter", XI(re.Match))
        if name == "re.compile":
            return XI(re.Pattern)
        if name == "re.sub" and len(args) > 2 and not (isinstance(args[2], P) and args[2].name in ("str", "int", "float")):
            return None                      # bytes give bytes
        gives, _, takes = LIB.get(name, "").partition(" ")
        if not gives:
            return None
        for c, t in zip(takes, args):
            if c != ".":
                self.numbers(name.replace("path.", "os.path."), [t], ("str", "bytes") if c == "s" else ("int", "float", "bool"),
                             "text" if c == "s" else "numbers")
        if gives == "match":
            return self.maybe_match()
        if gives.startswith("list"):
            return self.make(e, Seq, "list", ANY if gives == "list?" else STR)
        return P(gives) if gives != "?" else ANY

    def by_sample(self, obj, name, args, kw, e):
        out, bad, good = None, None, False
        if (name.startswith(".") or obj in XSAMPLE) and any(isinstance(m, P) and m.name == "str" and m.val is ...
                                                             for t in (*args, *kw.values()) for m in members(t)):
            return ANY                       # what the text says matters: rounding=...
        combos = [[]]
        for a in args:
            combos = [c + [m] for c in combos for m in members(a)]
            if len(combos) > 16:
                return ANY
        for c in combos:
            if any(isinstance(m, Inst) for m in c):
                return ANY
            try:
                vals = [loose(m) for m in c]
                if any(isinstance(v, (int, float)) and abs(v) > 1000 for v in vals):
                    vals = [SAMPLES[m.name] if isinstance(m, P) else v for m, v in zip(c, vals)]
                got = obj(*vals, **{k: sample(v) for k, v in kw.items()})
                t = self.type_of(got, e)
                out = self.join(out, t)
                good = True
            except TypeError as ex:
                bad = str(ex)
            except NoSample:
                return ANY
            except Exception:
                return ANY
        if not good and bad is not None:
            raise Wrong("E0201", f"`{name}(...)`: {bad}")
        return out if out is not None else ANY

    def bi_print(self, args, kw, e):
        for t in args:
            if isinstance(t, XI) and t.cls is CORO:
                raise Wrong("E0201", "this prints a coroutine, not its result", "await f(...)")
        return NONE

    def bi_len(self, args, kw, e):
        if args[0] is not ANY and not any(isinstance(t, Inst) and self.tuple_of(t.cls) for t in members(args[0])):
            fine = False
            for t in members(args[0]):
                if isinstance(t, P) and t.name not in ("str", "bytes") or isinstance(t, Seq) and t.kind == "iter" \
                        or isinstance(t, (Func, Bound)) or isinstance(t, Inst) and not t.cls.vague() and t.cls.find("__len__") is None:
                    continue
                fine = True
            if not fine:
                raise Wrong("E0201", f"`len` needs something that holds values, got {show(args[0])}")
        if isinstance(args[0], Seq) and args[0].kind in ("list", "tuple"):
            return P("int", of=(args[0], args[0].version, 0))
        return INT

    def numbers(self, name, args, kinds, what):
        for t in args:
            if t is not ANY and all(isinstance(m, (P, Seq, Map, Tup)) and not (isinstance(m, P) and m.name in kinds) for m in members(t)):
                raise Wrong("E0201", f"`{name}` needs {what}, got {show(t)}",
                            "int(x)" if what == "whole numbers" and not isinstance(t, (Seq, Map, Tup)) else None)

    def bi_range(self, args, kw, e):
        if not 1 <= len(args) <= 3:
            raise Wrong("E0202", f"`range` takes 1 to 3 arguments, got {len(args)}")
        self.numbers("range", args, ("int", "bool"), "whole numbers")
        if len(args) == 3 and isinstance(args[2], P) and args[2].val is not ... and not args[2].val:
            raise Wrong("E0201", "the step of `range` cannot be 0")
        return self.make(e, Seq, "range", INT)

    def bi_int(self, args, kw, e):
        if args:
            self.numbers("int", args[:1], ("int", "float", "str", "bool", "bytes"), "a number or text")
            self.numbers("int", args[1:], ("int", "bool"), "whole numbers")
            if len(args) == 2:
                self.numbers("int", args[:1], ("str", "bytes"), "text when it gets a base")
        return INT

    def bi_float(self, args, kw, e):
        self.numbers("float", args, ("int", "float", "str", "bool"), "a number or text")
        return FLOAT

    def bi_str(self, args, kw, e):
        return STR

    bi_repr = bi_input = bi_ascii = bi_str

    def bi_bool(self, args, kw, e):
        return BOOL

    bi_isinstance = bi_callable = bi_hasattr = bi_issubclass = bi_bool

    def bi_any(self, args, kw, e):
        self.items_of(args[0], e)
        return BOOL

    bi_all = bi_any

    def bi_id(self, args, kw, e):
        return INT

    bi_hash = bi_id

    def build(self, kind, args, e):
        return self.make(e, Seq, kind, *([self.filled(args[0], e)] if args else []))

    def filled(self, t, e):
        """The items of `t`, None while it has none."""
        if isinstance(t, (Seq, Map)) and (t.elem if isinstance(t, Seq) else t.key) is None:
            return None
        return self.items_of(t, e) if not isinstance(t, P) or t.name in ("str", "bytes") else self.item_kind(t, e)

    def bi_list(self, args, kw, e):
        return self.build("list", args, e)

    def bi_set(self, args, kw, e):
        return self.build("set", args, e)

    def bi_frozenset(self, args, kw, e):
        return self.build("frozenset", args, e)

    def bi_tuple(self, args, kw, e):
        if args and isinstance(args[0], Tup):
            return args[0]
        return self.build("tuple", args, e)

    def bi_sorted(self, args, kw, e):
        elem = self.filled(args[0], e)
        if "key" in kw:
            self.by_key(kw["key"], elem)
        else:
            self.ordered(elem)
        return self.make(e, Seq, "list", elem)

    def bi_reversed(self, args, kw, e):
        if isinstance(args[0], Seq) and args[0].kind in ("set", "iter"):
            raise Wrong("E0201", f"{article(args[0])} has no order: it cannot be reversed")
        return self.build("iter", args, e)

    def bi_iter(self, args, kw, e):
        return self.build("iter", args[:1], e) if len(args) == 1 else ANY

    def bi_next(self, args, kw, e):
        t = args[0]
        if isinstance(t, Seq) and t.kind == "iter":
            if len(args) > 1:
                return ANY if t.elem is None else self.join(t.elem, args[1])
            return t.elem if t.elem is not None else ANY
        if isinstance(t, (P, Tup, Map)) or isinstance(t, Seq):
            raise Wrong("E0201", f"`next` needs an iterator, got {show(t)}", "next(iter(x))")
        return ANY

    def bi_enumerate(self, args, kw, e):
        self.numbers("enumerate", args[1:], ("int", "bool"), "whole numbers")
        elem = self.filled(args[0], e)
        return self.make(e, Seq, "iter", *([Tup((INT, elem))] if elem is not None else []))

    def bi_zip(self, args, kw, e):
        elems = [self.filled(a, e) for a in args]
        return self.make(e, Seq, "iter", *([Tup(elems)] if elems and None not in elems else []))

    def bi_map(self, args, kw, e):
        if len(args) < 2:
            return ANY
        elems = [self.filled(a, e) for a in args[1:]]
        if None in elems:
            return self.make(e, Seq, "iter")
        out = None
        for m in members(args[0]):
            if isinstance(m, (P, Seq, Map, Tup, XI)):
                raise Wrong("E0201", f"{article(m)} cannot be called", "map(f, xs)")
            out = self.join(out, self.call(m, elems, {}, e) if isinstance(m, (Func, Cls)) else self.by_ext(m, elems, e))
        return self.make(e, Seq, "iter", out)

    def by_ext(self, f, args, e):
        if isinstance(f, Ext) and f.obj in (int, float, str, len, abs, bool, ord, chr):
            return self.call_ext(f.obj, args, {}, e)
        return ANY

    def bi_filter(self, args, kw, e):
        elem = self.filled(args[1], e) if len(args) > 1 else ANY
        if elem is not None and args:
            for m in members(args[0]):
                if isinstance(m, Func):
                    self.call(m, [elem], {}, e)
        return self.make(e, Seq, "iter", elem)

    def bi_sum(self, args, kw, e):
        start = args[1] if len(args) > 1 else kw.get("start")
        elem = self.filled(args[0], e)
        if elem is None or elem is ANY:
            return ANY
        if start is None:
            bad = [x for x in members(elem) if isinstance(x, (P, Seq, Map, Tup)) and not (
                isinstance(x, P) and x.name in ("int", "float", "bool", "complex"))]
            if len(bad) == len(members(elem)) or any(isinstance(x, P) and x.name == "str" for x in bad):
                raise Wrong("E0201", f"`sum` needs numbers, got {show(args[0])}",
                            '"".join(xs) joins strs' if isinstance(elem, P) and elem.name == "str" else None)
            if not all(isinstance(x, P) for x in members(elem)):
                return ANY
            return INT if isinstance(elem, P) and elem.name == "bool" else self.loosen(elem)
        self.binop(ast.Add(), start, elem, e)
        return start if isinstance(start, P) and start.name == "float" else ANY

    def extreme(self, name, args, kw, e):
        if not args:
            raise Wrong("E0202", f"`{name}` needs something to compare")
        if len(args) == 1:
            elem = self.filled(args[0], e)
        else:
            elem = None
            for a in args:
                elem = self.join(elem, self.loosen(a))
        if elem is None:
            return ANY
        if "key" in kw:
            self.by_key(kw["key"], elem)
        else:
            self.ordered(elem)
        return self.join(elem, kw["default"]) if "default" in kw else elem

    def bi_max(self, args, kw, e):
        return self.extreme("max", args, kw, e)

    def bi_min(self, args, kw, e):
        return self.extreme("min", args, kw, e)

    def bi_dict(self, args, kw, e):
        out = self.make(e, Map, "dict")
        for k, v in kw.items():
            self.put_item(out, P("str", k), v)
        for a in args[:1]:
            for m in members(a):
                if isinstance(m, Map):
                    self.put_all(out, m)
                else:
                    elem = self.filled(m, e)
                    if isinstance(elem, Tup) and len(elem.items) == 2:
                        self.put_item(out, *elem.items)
                    elif elem is not None:
                        self.escape(out)
        return out

    def bi_open(self, args, kw, e):
        if args:
            self.numbers("open", args[:1], ("str", "bytes", "int"), "a path")
        for k in ("encoding", "mode", "newline"):
            t = kw.get(k)
            if isinstance(t, (P, Seq, Map, Tup)) and not (isinstance(t, P) and t.name in ("str", "None")):
                raise Wrong("E0201", f"`{k}=` of `open` must be a str, got {show(t)}")
        mode = args[1] if len(args) > 1 else kw.get("mode")
        if isinstance(mode, P) and isinstance(mode.val, str) and not re.fullmatch("[rwaxbt+U]{1,4}", mode.val):
            raise Wrong("E0201", f"`open` has no mode {mode.val!r}", "open(path, mode)")
        c = file_class("r" if mode is None else mode.val if isinstance(mode, P) else None)
        return XI(c) if c else ANY

    def bi_getattr(self, args, kw, e):
        return ANY

    bi_type = bi_vars = bi_object = bi_memoryview = bi_bytes = bi_bytearray = bi_complex = bi_slice = bi_getattr

    def lib_collections_namedtuple(self, args, kw, e):
        if kw or len(args) != 2 or not isinstance(e, ast.Call) or not isinstance(e.args[0], ast.Constant):
            return ANY
        try:
            name, names = ast.literal_eval(e.args[0]), ast.literal_eval(e.args[1])
            collections.namedtuple(name, names)
        except ValueError as ex:
            if not str(ex).startswith("malformed"):
                raise Wrong("E0201", f"`namedtuple`: {ex}") from None
            return ANY
        except Exception:
            return ANY
        if id(e) not in self.made:
            c = self.made[id(e)] = Cls(name, [], False)
            self.classes.append(c)
            c.tup = names.replace(",", " ").split() if isinstance(names, str) else list(names)
            c.fields = [(k, False) for k in c.tup]
        return self.made[id(e)]

    def tuple_of(self, c):
        """The names of the items of a namedtuple."""
        return next((k.tup for k in c.mro() if k.tup is not None), None)

    def as_tuple(self, t):
        names = self.tuple_of(t.cls)
        held = [next((k.held[n] for k in t.cls.mro() if n in k.held), ANY) for n in names]
        return Tup(held)

    def lib_collections_defaultdict(self, args, kw, e):
        out = self.make(e, Map, "defaultdict")
        f = args[0] if args else None
        try:
            if isinstance(f, Func):
                d = self.call_func(f, [], {}, e)
            elif isinstance(f, Ext) and f.obj in (int, float, str, bool):
                d = P(f.obj.__name__)
            elif isinstance(f, Ext) and f.obj in (list, set):
                d = self.make((e, "default"), Seq, f.obj.__name__) if False else self.default(e, Seq, f.obj.__name__)
            elif isinstance(f, Ext) and f.obj is dict:
                d = self.default(e, Map, "dict")
            else:
                d = ANY
                if isinstance(f, P) and f.name != "None" or isinstance(f, (Seq, Map, Tup)):
                    raise Wrong("E0201", f"`defaultdict` needs a function that makes a value, got {show(f)}", "defaultdict(list), defaultdict(int)")
        except Wrong:
            raise
        out.default = d
        if out.val is None:
            out.val = d
        return out

    def default(self, e, cls, kind):
        key = (id(e), "default", kind)
        if key not in self.made:
            self.made[key] = cls(kind)
        return self.made[key]

    def lib_collections_Counter(self, args, kw, e):
        out = self.make(e, Map, "Counter")
        if args:
            for m in members(args[0]):
                elem = self.filled(m, e)
                if elem is not None:
                    self.put_item(out, elem, INT)
        return out

    def lib_collections_OrderedDict(self, args, kw, e):
        out = self.bi_dict(args, kw, e)
        o = self.make(e, Map, "OrderedDict")
        if out.key is not None:
            self.put_item(o, out.key, out.val)
        return o

    def lib_collections_deque(self, args, kw, e):
        return self.build("deque", args[:1], e)

    def a_list(self, name, args) -> None:
        if args and all(isinstance(m, (P, Tup, Map)) or isinstance(m, Seq) and m.kind != "list" or isinstance(m, Inst) and not m.cls.vague()
                        for m in members(args[0])):
            raise Wrong("E0201", f"`{name}`: first a list, got {show(args[0])}")

    def json_able(self, t, depth=0) -> None:
        """Something that JSON surely cannot hold."""
        bad, fix = None, None
        if depth > 5 or t is None:
            return
        if isinstance(t, Seq):
            if t.kind in ("list", "tuple"):
                return self.json_able(t.elem, depth + 1)
            bad, fix = article(t), "list(x)"
        elif isinstance(t, Map):
            if isinstance(t.key, Tup):
                raise Wrong("E0201", "JSON has no tuples as keys")
            for x in (*t.at.values(), t.val):
                self.json_able(x, depth + 1)
        elif isinstance(t, Tup):
            for x in t.items:
                self.json_able(x, depth + 1)
        elif isinstance(t, P) and t.name in ("bytes", "complex"):
            bad, fix = article(t), "x.decode()" if t.name == "bytes" else None
        elif isinstance(t, XI) and t.cls in CHECKED:
            bad, fix = article(t), "str(x)"
        elif isinstance(t, Inst) and not t.cls.vague() and not t.cls.mixed and not self.tuple_of(t.cls):
            bad, fix = f"an object of `{t.cls.name}`", "x.value" if t.cls.enum else "dataclasses.asdict(x)" if t.cls.fields is not None else "x.__dict__"
        elif isinstance(t, (Func, Bound)):
            bad = show(t)
        if bad:
            raise Wrong("E0201", f"JSON cannot hold {bad}", fix)

    def lib_json_dumps(self, args, kw, e):
        if args and not {"default", "cls"} & set(kw):
            self.json_able(args[0])
        return STR

    def lib_json_dump(self, args, kw, e):
        self.lib_json_dumps(args, kw, e)
        for t in args:
            if not (isinstance(t, (Seq, Map)) and flat(t)):
                self.unknown(t)
        return NONE

    def lib_heapq_heappush(self, args, kw, e):
        self.a_list("heappush", args)
        if len(args) == 2:
            self.changed(args[0])
            self.put(args[0], args[1])
        return NONE

    def lib_heapq_heappop(self, args, kw, e):
        self.a_list("heappop", args)
        if args:
            self.changed(args[0])
        return self.filled(args[0], e) or ANY

    def lib_heapq_heapify(self, args, kw, e):
        if args:
            self.changed(args[0])
        return NONE

    def lib_copy_deepcopy(self, args, kw, e):
        return args[0] if args else ANY

    lib_copy_copy = lib_copy_deepcopy

    def lib_functools_reduce(self, args, kw, e):
        return ANY

    def lib_functools_wraps(self, args, kw, e):
        return ANY

    def lib_csv_reader(self, args, kw, e):
        return self.make(e, Seq, "iter", self.make((e,)[0], Seq, "list", STR))

    def lib_csv_DictReader(self, args, kw, e):
        import csv
        return XI(csv.DictReader) if not {"restkey", "restval"} & set(kw) else ANY

    def lib_itertools_chain(self, args, kw, e):
        elem = None
        for a in args:
            elem = self.join(elem, self.filled(a, e))
        return self.make(e, Seq, "iter", *([elem] if elem is not None else []))

    def lib_itertools_product(self, args, kw, e):
        elems = [self.filled(a, e) for a in args]
        if kw or None in elems or any(isinstance(a, ast.Starred) for a in getattr(e, "args", ())):
            return ANY
        return self.make(e, Seq, "iter", Tup(elems))

    def lib_struct_pack(self, args, kw, e):
        f = args[0].val if args and isinstance(args[0], P) else None
        if not isinstance(f, (str, bytes)):
            return ANY
        import struct
        try:
            n = struct.calcsize(f)
            want = struct.unpack(f, bytes(n)) if n < 10000 else None
        except struct.error as ex:
            raise Wrong("E0201", f"`pack`: {ex}") from None
        if want is not None:
            if len(want) != len(args) - 1:
                raise Wrong("E0202", f"`pack`: the format takes {len(want)} value(s), got {len(args) - 1}")
            for w, t in zip(want, args[1:]):
                may = {int: ("int", "bool"), float: ("int", "float", "bool"), bytes: ("bytes",)}.get(type(w))
                if may and t is not ANY and all(isinstance(m, (P, Seq, Map, Tup)) and not (isinstance(m, P) and m.name in may) for m in members(t)):
                    raise Wrong("E0201", f"`pack` needs {may[0]} here, got {show(t)}")
        return P("bytes")

    def lib_itertools_combinations(self, args, kw, e):
        if len(args) == 2:
            elem = self.filled(args[0], e)
            self.numbers("combinations", args[1:], ("int", "bool"), "a whole number")
            return self.make(e, Seq, "iter", *([self.make(e, Seq, "tuple", elem)] if elem is not None else []))
        return ANY


def only_none(t) -> bool:
    return isinstance(t, P) and t.name == "None"


def truth(test):
    return bool(test.value) if isinstance(test, ast.Constant) else None


def gives(body) -> bool:
    """Is the last line, of some way through it, the value of a function?"""
    s = body[-1] if body else None
    return isinstance(s, ast.Expr) and not (isinstance(s.value, ast.Constant) and len(body) == 1) or \
        isinstance(s, ast.If) and (gives(s.body) or gives(s.orelse))


def bare(node) -> bool:
    """def f(self): ... -- a method that another class defines."""
    return any(trees.text(d).endswith("abstractmethod") for d in node.decorator_list) or all(
        isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is not None for s in node.body)


NT = collections.namedtuple("NT", "")


def number(e) -> int:
    """The int that is written there; ValueError if it is not one."""
    if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub, ast.Mult)):
        return OPS[type(e.op)][1](number(e.left), number(e.right))
    v = ast.literal_eval(e)
    if type(v) is not int:
        raise ValueError
    return v


def leaves(body) -> bool:
    """May the loop with this body end before its time, or skip a part of its body?"""
    return any(isinstance(n, (ast.Break, ast.Continue, ast.Return, ast.Raise, ast.Try, ast.With, ast.Yield, ast.YieldFrom, ast.Match, ast.Assert))
               or isinstance(n, ast.Call) and "exit" in trees.text(n.func) for s in body for n in trees.walk(s))


def certain(body, i: str):
    """The subscripts in the body of a loop over `i` that are looked up every time through."""
    todo = list(body)
    while todo:
        n = todo.pop(0)
        if isinstance(n, ast.Subscript):
            yield n
        if isinstance(n, (ast.If, ast.While)):
            todo.append(n.test)
        elif isinstance(n, ast.For):
            todo.append(n.iter)
            if not any(isinstance(x, ast.Name) and x.id == i for x in trees.walk(n.iter)):
                todo += n.body
        elif isinstance(n, ast.BoolOp):
            todo.append(n.values[0])
        elif isinstance(n, ast.IfExp):
            todo.append(n.test)
        elif isinstance(n, ast.Compare):
            todo += [n.left, n.comparators[0]]
        elif isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            todo.append(n.generators[0].iter)
        elif not isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            todo += trees.children(n)


FITS = {f: (lo, hi, kw.split()) for f, lo, hi, kw in (
    (print, 0, 99, "sep end file flush"), (len, 1, 1, ""), (sorted, 1, 1, "key reverse"), (sum, 1, 2, "start"),
    (open, 1, 2, "mode encoding newline errors"), (enumerate, 1, 2, "start"), (isinstance, 2, 2, ""), (abs, 1, 1, ""), (ord, 1, 1, ""),
    (chr, 1, 1, ""), (repr, 1, 1, ""), (any, 1, 1, ""), (all, 1, 1, ""), (round, 1, 2, ""), (input, 0, 1, ""), (divmod, 2, 2, ""),
    (reversed, 1, 1, ""), (list, 0, 1, ""), (set, 0, 1, ""), (tuple, 0, 1, ""), (float, 0, 1, ""), (int, 0, 1, ""), (str, 0, 1, ""),
    (range, 1, 3, ""), (zip, 0, 99, ""), (collections.Counter, 0, 1, ""), (collections.deque, 0, 2, "maxlen"), (collections.defaultdict, 0, 2, ""))}


FITS_TOO = {(m, f): (lo, hi, kw.split()) for m, f, lo, hi, kw in (      # (of modules that are not loaded for this)
    ("re", "sub", 3, 5, "count flags"), ("re", "split", 2, 4, "maxsplit flags"), ("builtins", "max", 1, 99, "key default"),
    ("builtins", "min", 1, 99, "key default"), ("decimal", "Decimal", 0, 2, ""), ("fractions", "Fraction", 0, 2, ""),
    ("datetime", "timedelta", 0, 7, "days seconds microseconds milliseconds minutes hours weeks"), ("datetime", "date", 3, 3, ""),
    ("datetime", "datetime", 3, 8, "hour minute second microsecond tzinfo fold"), ("datetime", "time", 0, 5, "hour minute second"),
    ("json", "load", 1, 1, "parse_float parse_int object_hook"), ("_csv", "reader", 1, 2, "delimiter quotechar skipinitialspace"),
    ("math", "hypot", 0, 99, ""), ("builtins", "next", 1, 2, ""), ("builtins", "map", 2, 99, ""), ("builtins", "bool", 0, 1, ""),
    ("builtins", "frozenset", 0, 1, ""), ("builtins", "dict", 0, 1, ""), ("builtins", "type", 1, 1, ""))}


def fits(obj, args, kw) -> bool:
    """Is this surely a right number of arguments? The module `inspect`, which knows better, takes long to load."""
    if isinstance(obj, types.FunctionType) and (obj.__module__, obj.__qualname__) not in FITS_TOO:
        co, n = obj.__code__, len(args)
        return not (kw or co.co_kwonlyargcount or hasattr(obj, "__wrapped__") or hasattr(obj, "__signature__")) and (
            co.co_argcount - len(obj.__defaults__ or ()) <= n <= co.co_argcount)
    text = getattr(obj, "__text_signature__", None)
    if isinstance(obj, (types.BuiltinFunctionType, types.MethodDescriptorType)) and text and not kw and "*" not in text and "(" not in text[1:]:
        names = [p for p in (p.strip() for p in text.strip("()").split(",")) if p not in ("", "/")]
        if names and names[0][0] == "$" and isinstance(obj, types.BuiltinFunctionType):
            del names[0]
        return sum("=" not in p for p in names) <= len(args) <= len(names)
    try:
        lo, hi, names = FITS[obj]
    except (KeyError, TypeError):
        at = getattr(obj, "__module__", None), getattr(obj, "__qualname__", None)
        if at not in FITS_TOO:
            return not kw and at[0] == "builtins" and isinstance(obj, type) and issubclass(obj, BaseException) and at[1] in (
                "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError", "Exception", "ZeroDivisionError", "SyntaxError")
        lo, hi, names = FITS_TOO[at]
    return lo <= len(args) <= hi and all(k in names for k in kw)


@functools.cache
def signed(obj):
    if isinstance(obj, (types.BuiltinFunctionType, types.MethodDescriptorType)) and obj.__text_signature__ is None:
        return ValueError("it does not say")
    import inspect
    try:
        return inspect.signature(obj)
    except ValueError as ex:
        return ex


def signature(obj):
    """inspect.signature, which takes long to read that of a function in C."""
    try:
        s = signed(obj)
    except TypeError:                   # no key of a dict, or no function
        s = signed.__wrapped__(obj)
    if isinstance(s, ValueError):
        raise s
    return s


@functools.cache
def asked(node) -> frozenset:
    """The variables that a function tests: whether they are None, or anything at all."""
    out = set()
    for n in trees.walk(node):
        for x in ([n.left] if isinstance(n, ast.Compare) and any(isinstance(c, ast.Constant) and c.value is None for c in n.comparators)
                  else [n.test] if isinstance(n, (ast.If, ast.IfExp, ast.While, ast.Assert)) else n.values if isinstance(n, ast.BoolOp)
                  else [n.operand] if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not) else n.args if isinstance(n, ast.Call) and
                  isinstance(n.func, ast.Name) and n.func.id in ("bool", "isinstance", "all", "any") else ()):
            if isinstance(x, ast.Name):
                out.add(x.id)
    return frozenset(out)


@functools.cache
def has_inner(node) -> bool:
    """Does the function hold another one, which may read its variables?"""
    return any(n is not node and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)) for n in trees.walk(node))


@functools.cache
def has_yield(node) -> bool:
    todo = list(node.body)
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo += trees.children(n)
    return False


def harmless(name) -> bool:
    """Can this module of the standard library be loaded to look at it? Not if loading it does something
    (antigravity opens a browser), nor if a file of the same name would be loaded in its place."""
    import os
    top = name.split(".")[0]
    if top in ("antigravity", "this", "idlelib", "turtle", "turtledemo", "tkinter", "test", "ensurepip", "venv") or "__main__" in name:
        return False
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return False
    if spec is None:
        return False
    if spec.origin in ("built-in", "frozen"):
        return True
    home = [os.path.dirname(os.path.realpath(os.__file__)), os.path.dirname(os.path.realpath(sys.base_prefix + "/DLLs/x"))]
    at = os.path.realpath(spec.origin or "")
    return any(at.startswith(h + os.sep) for h in home) and "site-packages" not in at


def outside_has(cls, name: str) -> bool:
    """A class from outside the program has `name`, or declares it for its objects (`training: bool` in nn.Module, set in
    its `__init__`)."""
    if hasattr(cls, name):
        return True
    for k in getattr(cls, "__mro__", ()):
        try:
            if name in (k.__dict__.get("__annotations__") or getattr(k, "__annotations__", {})):
                return True
        except Exception:                # (an annotation that cannot be worked out)
            return True
    return False


def near(name, known, how=0.7) -> str | None:
    import difflib
    got = difflib.get_close_matches(name, [k for k in known if k != name], 1, how)
    return f"did you mean `{got[0]}`?" if got else None


def article(t) -> str:
    s = show(t)
    if s == "None" or s.startswith(("the ", "`")):
        return s
    return ("an " if s[:1] in "aeiou" else "a ") + s


def wrap(v):
    if isinstance(v, types.ModuleType):
        return Mod(v) if v.__name__.split(".")[0] in sys.stdlib_module_names or v.__name__ in TORCH else ANY
    if type(v).__module__ == "torch" and type(v).__name__ == "dtype":
        from .pytensors import TO
        return TO(type(v), v)
    if type(v) in (bool, int, float, str, bytes) or v is None:
        return P(type(v).__name__, v) if v is not None else NONE
    return Ext(v) if callable(v) else ANY
