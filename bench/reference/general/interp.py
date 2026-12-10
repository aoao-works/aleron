import re
import sys

sys.setrecursionlimit(20000)


class Fail(Exception):
    pass


class Back(Exception):
    pass


class Parser:
    def __init__(self, s):
        self.t = re.findall(r"\d+|\w+|<=|>=|==|!=|[-+*/%()<>,=]", s)
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else ""

    def next(self):
        self.i += 1
        return self.t[self.i - 1]

    def level(self, k):
        ops = [("or",), ("and",), ("<", "<=", ">", ">=", "==", "!="), ("+", "-"), ("*", "/", "%")]
        if k == len(ops):
            return self.unary()
        a = self.level(k + 1)
        while self.peek() in ops[k]:
            a = (self.next(), a, self.level(k + 1))
        return a

    def unary(self):
        if self.peek() == "-":
            self.next()
            return ("neg", self.unary())
        x = self.next()
        if x == "(":
            a = self.level(0)
            self.next()
            return a
        if x.isdigit():
            return ("num", int(x))
        if self.peek() == "(":
            return ("call", x, self.args())
        return ("var", x)

    def args(self):
        out = []
        self.next()
        while self.peek() != ")":
            out.append(self.level(0))
            if self.peek() == ",":
                self.next()
        self.next()
        return out


def expressions(s):
    p = Parser(s)
    out = [p.level(0)]
    while p.peek() == ",":
        p.next()
        out.append(p.level(0))
    return out


lines = [x.strip() for x in open("program.txt", encoding="utf-8").read().split("\n")]
fns = {}


def block(i, ends):
    out = []
    while True:
        while i < len(lines) and (not lines[i] or lines[i].startswith("#")):
            i += 1
        if i >= len(lines) or lines[i] in ends:
            return out, i
        s = lines[i]
        word, _, rest = s.partition(" ")
        if word == "if":
            yes, j = block(i + 1, ("else", "end"))
            no = []
            if lines[j] == "else":
                no, j = block(j + 1, ("end",))
            out.append(("if", i + 1, expressions(rest)[0], yes, no))
            i = j + 1
        elif word == "while":
            body, j = block(i + 1, ("end",))
            out.append(("while", i + 1, expressions(rest)[0], body))
            i = j + 1
        elif word == "def":
            name, _, ps = rest.partition("(")
            body, j = block(i + 1, ("end",))
            fns[name.strip()] = ([p.strip() for p in ps.rstrip(") ").split(",") if p.strip()], body)
            i = j + 1
        else:
            m = re.match(r"(\w+)\s*=(?!=)(.*)", s)
            if word in ("print", "return"):
                out.append((word, i + 1, expressions(rest)))
            elif m:
                out.append(("set", i + 1, m[1], expressions(m[2])[0]))
            else:
                out.append(("do", i + 1, expressions(s)[0]))
            i += 1


OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "<": lambda a, b: int(a < b), "<=": lambda a, b: int(a <= b),
       ">": lambda a, b: int(a > b), ">=": lambda a, b: int(a >= b), "==": lambda a, b: int(a == b), "!=": lambda a, b: int(a != b)}


def ev(e, env):
    op = e[0]
    if op == "num":
        return e[1]
    if op == "var":
        if e[1] not in env:
            raise Fail(f"no variable {e[1]}")
        return env[e[1]]
    if op == "neg":
        return -ev(e[1], env)
    if op == "and":
        return int(ev(e[1], env) != 0 and ev(e[2], env) != 0)
    if op == "or":
        return int(ev(e[1], env) != 0 or ev(e[2], env) != 0)
    if op == "call":
        if e[1] not in fns:
            raise Fail(f"no function {e[1]}")
        ps, body = fns[e[1]]
        if len(ps) != len(e[2]):
            raise Fail(f"{e[1]} takes {len(ps)} arguments")
        vals = [ev(x, env) for x in e[2]]
        try:
            run(body, dict(zip(ps, vals)))
        except Back as r:
            return r.args[0]
        return 0
    a, b = ev(e[1], env), ev(e[2], env)
    if op in "/%":
        if b == 0:
            raise Fail("division by zero")
        return a // b if op == "/" else a % b
    return OPS[op](a, b)


def run(body, env):
    for s in body:
        try:
            if s[0] == "set":
                env[s[2]] = ev(s[3], env)
            elif s[0] == "print":
                print(*[ev(x, env) for x in s[2]])
            elif s[0] == "return":
                raise Back(ev(s[2][0], env))
            elif s[0] == "do":
                ev(s[2], env)
            elif s[0] == "if":
                go = ev(s[2], env)
            elif s[0] == "while":
                go = ev(s[2], env)
        except Fail as x:
            if len(x.args) == 1:
                x.args = (x.args[0], s[1])
            raise
        if s[0] == "if":
            run(s[3] if go else s[4], env)
        elif s[0] == "while":
            while go:
                run(s[3], env)
                try:
                    go = ev(s[2], env)
                except Fail as x:
                    if len(x.args) == 1:
                        x.args = (x.args[0], s[1])
                    raise


prog, _ = block(0, ())
try:
    run(prog, {})
except Fail as x:
    print(f"line {x.args[1]}: {x.args[0]}")
