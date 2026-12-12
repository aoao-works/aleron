"""What opens a web application to whoever visits it, and protections that protect little.

  E0710  what a visitor sends becomes a page, a template, a path or an address
  E0711  a protection that is off: debug=True for all to reach, a token that nobody checks
  E0708  the key of the application, written into it
  W0702  a protection that protects little

A value is followed inside one function only, from the request to where it is used. What has been looked at by an `if`, or has been
through a function that is not known here, is taken to be safe: what is reported is wrong."""
from __future__ import annotations

import ast
import re

from . import trees
from .diagnostics import Diag

WORDS = ("flask", "fastapi", "django", "starlette", "bottle", "quart", "aiohttp", "sanic", "http.server", "jwt", "hmac", "mktemp", "chmod",
         "namelist", "infolist", "MODE_ECB", "autoescape", "itsdangerous", "passw", "pbkdf2", "modes.", "SECRET_KEY", "secret_key")
PAGES = {"flask", "quart", "bottle"}                         # what a function returns is a page
FASTAPI = {"fastapi", "starlette"}
WEB = PAGES | FASTAPI | {"django", "aiohttp", "sanic"}
SENT = {"args", "form", "values", "json", "data", "cookies", "headers", "files", "GET", "POST", "FILES", "query_params", "path_params", "query", "forms",
        "get_json", "body", "match_info", "params", "stream", "get_data"}
ROUTES = {"route", "get", "post", "put", "delete", "patch", "websocket"}
SAME = {"strip", "lower", "upper", "get", "getlist", "get_json", "json", "read", "decode", "encode", "replace", "split", "lstrip", "rstrip", "title", "pop",
        "get_data", "form", "body", "filename", "removeprefix", "removesuffix", "capitalize"}       # methods that give much the same
THROUGH = {"str", "join", "Path", "PurePath", "unquote", "unquote_plus", "parse_qs", "urlparse", "urlsplit", "normpath", "abspath", "format"}
TEMPLATES = {"render_template_string", "from_string", "Template"}
FILES = {"open", "send_file", "FileResponse", "remove", "unlink", "rmtree", "FileField"}
OWN_FILES = {"read_text", "read_bytes", "write_text", "write_bytes", "unlink"}
GUARDS = {"secure_filename", "safe_join", "is_relative_to", "commonpath", "send_from_directory", "relative_to"}
LOOKS = re.compile(r"(^|_)(password|passwd|passphrase|secret_?key|api_?key|private_?key|access_token|refresh_token|cvv|ssn)$", re.I)
PAGE = "it can hold a script that runs in the browser of whoever sees it (XSS)"


def name_of(c) -> str | None:
    f = c.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None


def inside(scope):
    """The nodes of a function (or the module), without those of the functions and classes in it."""
    todo = list(scope.body)
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            todo += trees.children(n)


def last(e) -> str:
    """The last name of `user.password`, `row["password"]`, `password`."""
    if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Constant):
        return str(e.slice.value)
    return e.attr if isinstance(e, ast.Attribute) else e.id if isinstance(e, ast.Name) else ""


class Scope:
    def __init__(self, f, web, server: bool):
        self.f, self.web, self.server = f, web, server
        self.nodes = list(inside(f))
        self.nodes.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
        self.sent, self.pages, self.route = set(), set(), None
        self.checked = set()
        for n in self.nodes:
            test = getattr(n, "test", None)
            if isinstance(test, ast.AST):
                for x in trees.walk(test):
                    if isinstance(x, ast.Compare) and not any(isinstance(c, ast.Constant) and c.value is None for c in x.comparators) or isinstance(x, ast.Call):
                        self.checked |= {y.id for y in trees.walk(x) if isinstance(y, ast.Name)}
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in f.decorator_list:
                if isinstance(d, ast.Call) and name_of(d) in ROUTES and d.args and isinstance(p := d.args[0], ast.Constant) and str(p.value)[:1] == "/":
                    self.route = str(p.value)
                    self.html = any(k.arg == "response_class" and "HTML" in trees.text(k.value) for k in d.keywords)
            args = f.args.posonlyargs + f.args.args
            given = dict(zip(reversed([a.arg for a in args]), reversed(f.args.defaults))) | {a.arg: k for a, k in zip(f.args.kwonlyargs, f.args.kw_defaults)}
            args += f.args.kwonlyargs
            for a in args if self.route is not None else ():
                kind = trees.text(a.annotation) if a.annotation is not None else None
                if kind in (None, "str", "Optional[str]", "str | None") and (web & FASTAPI and kind or re.search(
                        rf"<((string|path):)?{a.arg}>|\{{{a.arg}(:path)?\}}", self.route)) and not (
                            isinstance(x := given.get(a.arg), ast.Call) and name_of(x) in ("Depends", "Security")):
                    self.sent.add(a.arg)
        for _ in range(3):
            for n in self.nodes:
                if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and n.value is not None:
                    names = [x.id for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) for x in trees.walk(t) if isinstance(x, ast.Name)]
                    if self.page(n.value):
                        self.pages |= set(names)
                    if self.is_sent(n.value):
                        self.sent |= set(names) - self.checked
                elif isinstance(n, (ast.For, ast.AsyncFor)) and (self.is_sent(n.iter) or isinstance(n.iter, ast.Call) and name_of(n.iter) == "namelist"):
                    self.sent |= {x.id for x in trees.walk(n.target) if isinstance(x, ast.Name)} - self.checked
        self.sent -= self.checked

    def is_sent(self, e) -> bool:
        """Is this, or is there in it, what a visitor sends?"""
        s = self.is_sent
        if isinstance(e, ast.Name):
            return e.id in self.sent
        if isinstance(e, ast.Attribute):
            if isinstance(e.value, ast.Name) and e.value.id in ("request", "req") and self.web:
                return e.attr in SENT
            return self.server and e.attr == "path" and trees.text(e.value) == "self" or s(e.value)
        if isinstance(e, ast.Subscript):
            return s(e.value)
        if isinstance(e, ast.Call):
            name = name_of(e)
            return name in SAME and isinstance(e.func, ast.Attribute) and s(e.func.value) or name in THROUGH and any(
                s(a) for a in (*e.args, *(k.value for k in e.keywords)))
        if isinstance(e, ast.BinOp):
            return s(e.left) or s(e.right)
        if isinstance(e, ast.JoinedStr):
            return any(isinstance(v, ast.FormattedValue) and s(v.value) for v in e.values)
        if isinstance(e, (ast.Tuple, ast.List)):
            return any(s(x) for x in e.elts)
        if isinstance(e, ast.BoolOp):
            return any(s(x) for x in e.values)
        if isinstance(e, ast.IfExp):
            return s(e.body) or s(e.orelse)
        return isinstance(e, (ast.Await, ast.NamedExpr)) and s(e.value)

    def page(self, e, any_text: bool = False) -> bool:
        """Text of a page with what a visitor sends in it, as it is."""
        while isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in ("encode", "strip"):
            e = e.func.value
        if isinstance(e, ast.Name):
            return e.id in self.pages
        built = isinstance(e, (ast.JoinedStr, ast.BinOp)) or isinstance(e, ast.Call) and name_of(e) in ("format", "join")
        if isinstance(e, ast.BinOp) and any(isinstance(x, ast.Name) and x.id in self.pages for x in (e.left, e.right)):
            return True
        return built and self.is_sent(e) and (any_text or any(
            isinstance(x, ast.Constant) and re.search(r"<[a-zA-Z!/]", str(x.value)) for x in trees.walk(e)))

    def starts(self, e) -> bool:
        """Does this address begin with what a visitor sends?"""
        if isinstance(e, ast.JoinedStr):
            return bool(e.values) and isinstance(e.values[0], ast.FormattedValue) and self.is_sent(e.values[0].value)
        if isinstance(e, ast.BinOp):
            return self.starts(e.left)
        return isinstance(e, (ast.Name, ast.Attribute, ast.Subscript, ast.Call, ast.BoolOp)) and self.is_sent(e)

    def find(self, err) -> None:
        guarded = any(isinstance(n, ast.Call) and name_of(n) in GUARDS for n in self.nodes)
        for n in self.nodes:
            if isinstance(n, ast.Return) and self.route is not None and n.value is not None:
                v = n.value
                if isinstance(v, ast.Tuple) and v.elts and not any(isinstance(x, ast.Dict) for x in v.elts):
                    v = v.elts[0]
                if self.web & PAGES and self.page(v, True) or self.web & FASTAPI and self.html and self.page(v):
                    err("E0710", n, f"what a visitor sends is put into the page as it is: {PAGE}", "escape(x), from markupsafe")
            if not isinstance(n, ast.Call) or not n.args and not isinstance(n.func, ast.Attribute):
                continue
            name, a = name_of(n), n.args[0] if n.args else None
            kind = next((str(k.value.value) for k in n.keywords if k.arg in ("mimetype", "content_type", "media_type") and isinstance(k.value, ast.Constant)), None)
            if a is not None and (name in ("HTMLResponse", "Markup", "mark_safe") or name in ("make_response", "HttpResponse", "Response") and (
                    "html" in kind if kind else not self.web & FASTAPI)) and self.page(a):
                err("E0710", n, f"what a visitor sends is put into the page as it is: {PAGE}", "escape(x), from markupsafe")
            elif name == "write" and self.server and a is not None and self.page(a):
                err("E0710", n, f"what a visitor sends is put into the page as it is: {PAGE}", "html.escape(x)")
            elif name in TEMPLATES and a is not None and self.web and (self.is_sent(a) or self.page(a)):
                err("E0710", n, "what a visitor sends becomes a template, which can run anything on the server", 'a value of the template: {{ x }}, with x=x')
            elif not guarded and (name in FILES and a is not None and self.is_sent(a) or name in OWN_FILES and isinstance(n.func, ast.Attribute) and self.is_sent(
                    n.func.value) or name == "save" and a is not None and isinstance(n.func, ast.Attribute) and self.is_sent(a)):
                err("E0710", n, "a name from outside becomes a path: `../` in it leads to any file", "secure_filename(x), from werkzeug.utils" if self.web & PAGES
                    else "os.path.basename(x)")
            elif name in ("redirect", "RedirectResponse", "HttpResponseRedirect") and a is not None and self.starts(a):
                err("E0710", n, "a visitor says where this leads: a link to your application that ends at another one (phishing)", "only a path of your own: url_for(...)")


def find(tree, src: str) -> list:
    out, seen = [], set()

    def err(code, n, msg, fix):
        if (code, n.lineno) not in seen:
            seen.add((code, n.lineno))
            out.append(Diag(code, msg, n.lineno, n.col_offset + 1, fix=fix))
    nodes = list(trees.walk(tree))
    tops = {m.split(".")[0] for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom))
            for m in ([n.module or ""] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names])}
    web = tops & WEB
    servers = {f for c in nodes if isinstance(c, ast.ClassDef) and any("HTTPRequestHandler" in trees.text(b) for b in c.bases) for f in c.body}
    if web or servers or "namelist" in src:
        for f in [tree, *(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))]:
            Scope(f, web, f in servers).find(err)
    consts, macs = {}, set()
    for n in nodes:
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t, v = n.targets[0], n.value
            if isinstance(t, ast.Name) and isinstance(v, ast.Constant) and isinstance(v.value, (str, bytes)):
                consts[t.id] = v
            if is_mac(v):
                macs.add(trees.text(t))
            if isinstance(v, ast.Constant) and isinstance(v.value, (str, bytes)) and v.value and (web & PAGES or "django" in tops or "jwt" in tops) and (
                    last(t).upper() == "SECRET_KEY"):
                err("E0708", n, "the key of the application is written here: whoever has it can sign in as anybody", 'os.environ["SECRET_KEY"]')
    for n in nodes:
        if isinstance(n, ast.Call):
            call(n, err, web, tops, consts)
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Eq, ast.NotEq)):
            a, b = n.left, n.comparators[0]
            if any(is_mac(x) or trees.text(x) in macs for x in (a, b)):
                err("W0702", n, "`==` of a signature: the time it takes tells how much of a guess is right", "hmac.compare_digest(a, b)")
            elif (web or "sqlite3" in tops) and all(last(x).lower() in ("password", "passwd", "pwd") for x in (a, b)) and any(
                    isinstance(x, (ast.Attribute, ast.Subscript)) for x in (a, b)) and trees.text(a) != trees.text(b):
                err("W0702", n, "passwords that are kept as they are: whoever gets the data has them all", "hashlib.scrypt, with a salt of its own")
    return out


def is_mac(e) -> bool:
    return isinstance(e, ast.Call) and name_of(e) in ("hexdigest", "digest") and isinstance(e.func, ast.Attribute) and (
        isinstance(v := e.func.value, ast.Call) and trees.text(v.func) == "hmac.new")


def call(n, err, web, tops, consts) -> None:
    name, whole, kw = name_of(n), trees.text(n.func), {k.arg: k.value for k in n.keywords if k.arg}

    def true(k) -> bool:
        return isinstance(v := kw.get(k), ast.Constant) and v.value is True

    def fixed(e) -> bool:
        return isinstance(e, ast.Constant) and isinstance(e.value, (str, bytes)) or isinstance(e, ast.Name) and e.id in consts or isinstance(
            e, ast.BinOp) and isinstance(e.op, ast.Mult) and fixed(e.left)
    if name == "run" and tops & PAGES and true("debug"):
        wide = isinstance(h := kw.get("host"), ast.Constant) and h.value not in ("127.0.0.1", "localhost")
        err("E0711" if wide else "W0702", n, "debug=True: whoever reaches a page of this can run code on this machine", "leave it out")
    elif name == "decode" and whole.startswith("jwt.") and (
            isinstance(o := kw.get("options"), ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "verify_signature" and isinstance(
                v, ast.Constant) and v.value is False for k, v in zip(o.keys, o.values)) or isinstance(v := kw.get("verify"), ast.Constant) and v.value is False
            or "algorithms" in kw and "none" in trees.text(kw["algorithms"]).lower()):
        err("E0711", n, "nobody checks who signed this token: anyone can write one", 'jwt.decode(token, key, algorithms=["HS256"])')
    elif name in ("encode", "decode") and whole.startswith("jwt.") and len(n.args) > 1 and fixed(n.args[1]):
        err("E0708", n, "the key that signs is written here: whoever has it can sign in as anybody", 'os.environ["JWT_KEY"]')
    elif name in ("Serializer", "URLSafeSerializer", "URLSafeTimedSerializer", "TimestampSigner", "Signer") and "itsdangerous" in tops and n.args and fixed(n.args[0]):
        err("E0708", n, "the key that signs is written here: whoever has it can sign in as anybody", 'os.environ["SECRET_KEY"]')
    elif true("allow_credentials") and "*" in trees.text(kw.get("allow_origins", n)) and "allow_origins" in kw or name == "CORS" and true("supports_credentials") and (
            not {"origins", "resources"} & kw.keys() or "origins" in kw and "*" in trees.text(kw["origins"])):
        err("E0711", n, "any page on the internet may use this as the visitor who is signed in", "name the pages: allow_origins=[\"https://...\"]")
    elif whole in ("tempfile.mktemp", "mktemp") and "tempfile" in tops:
        err("W0702", n, "another program can make this file first", "tempfile.mkstemp()")
    elif name == "chmod" and n.args and isinstance(m := n.args[-1], ast.Constant) and type(m.value) is int and m.value & 2:
        err("W0702", n, "anybody on this machine may write to it", "0o600, or 0o644")
    elif name == "new" and any(isinstance(a, ast.Attribute) and a.attr == "MODE_ECB" for a in (*n.args, *kw.values())):
        err("W0702", n, "ECB shows which parts of a text are the same", "AES.MODE_GCM")
    elif name in ("CBC", "CTR", "GCM", "OFB", "CFB") and whole.startswith("modes.") and n.args and fixed(n.args[0]):
        err("W0702", n, "the same start for every text gives away what they have in common", "os.urandom(16)")
    elif name == "pbkdf2_hmac" and len(n.args) > 2 and (fixed(n.args[2]) or len(n.args) > 3 and isinstance(c := n.args[3], ast.Constant) and type(
            c.value) is int and c.value < 100000):
        err("W0702", n, "passwords of this can be tried out fast", "salt=os.urandom(16), kept beside it; 600000 times")
    elif name == "Environment" and "jinja2" in tops and isinstance(v := kw.get("autoescape"), ast.Constant) and v.value is False and web:
        err("W0702", n, f"autoescape=False: what a visitor sends is put into the page as it is; {PAGE}", "autoescape=True")
    elif name in ("debug", "info", "warning", "error", "critical", "exception") and re.match(r"(logging|log|logger|app\.logger|self\.log(ger)?)\.", whole):
        for a in n.args:
            for x in ([v.value for v in a.values if isinstance(v, ast.FormattedValue)] if isinstance(a, ast.JoinedStr) else [a]):
                if LOOKS.search(last(x)):
                    err("W0702", n, f"`{trees.text(x)}` in a log: whoever reads the log has it", "leave it out")
