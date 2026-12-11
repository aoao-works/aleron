"""Data of the general agent tasks (bench/tasks/{logs,ledger,deps,maze,spans,grades}.md), written once."""
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def save(task, name, lines):
    (DATA / task).mkdir(exist_ok=True)
    (DATA / task / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def logs(r):
    out = []
    for i in range(600):
        k = r.random()
        if k < 0.03:
            out.append(r.choice(["", "garbage", "10:99 ERROR auth 5", "09:15 WARN cart", "11:20 INFO auth fast"]))
            continue
        out.append(f"{r.randint(8, 19):02}:{r.randint(0, 59):02} {r.choice(['INFO'] * 6 + ['WARN'] * 2 + ['ERROR'])} "
                   f"{r.choice(['auth', 'cart', 'pay', 'search'])} {r.randint(1, 900)}")
    save("logs", "app.txt", out)


def ledger(r):
    names, out = ["ann", "bob", "cy", "dee"], []
    for i in range(80):
        a, b = r.sample(names + ["eve"], 2)
        out.append(r.choice([f"deposit {a} {r.randint(-5, 90)}", f"deposit {a} {r.randint(20, 150)}", f"withdraw {a} {r.randint(1, 120)}",
                             f"transfer {a} {b} {r.randint(1, 80)}", f"deposit {a} {r.randint(10, 90)}",
                             f"close {a}", f"deposit {a} {r.choice(['ten', '3x', '20'])}", f"refund {a} 5"][: 8 if i % 4 == 0 else 6]))
    save("ledger", "commands.txt", out)


def deps(r):
    n = [f"m{i:02}" for i in range(24)]
    out = []
    for i, m in enumerate(n[:20]):
        out.append(f"{m}: " + " ".join(sorted(r.sample(n[i + 1:20], min(19 - i, r.randint(0, 3))))))
    out += ["m20: m21", "m21: m22 m03", "m22: m20", "m23: m22 m05"]
    r.shuffle(out)
    save("deps", "deps.txt", [s.rstrip() for s in out])


def maze(r):
    h, w = 24, 40
    g = [["#" if r.random() < 0.22 else str(r.randint(1, 9)) for _ in range(w)] for _ in range(h)]
    g[0][0], g[h - 1][w - 1] = "S", "E"
    g[0][1] = g[1][1] = g[1][0] = g[h - 1][w - 2] = g[h - 2][w - 1] = g[h - 2][w - 2] = "2"
    save("maze", "maze.txt", ["".join(row) for row in g])


def spans(r):
    t = lambda m: f"{m // 60:02}:{m % 60:02}"
    out = ["room,start,end"]
    for i in range(60):
        a = r.randrange(9 * 60, 17 * 60, 5)
        b = a + r.choice([15, 20, 30, 45])
        room = r.choice("ABCD")
        k = r.random()
        out.append(f"{room},{t(b)},{t(a)}" if k < 0.06 else f"{room},{t(a)},late" if k < 0.1 else
                   f"{room},{t(a)}" if k < 0.13 else f"{room},{t(a)},{t(b)}")
    save("spans", "bookings.csv", out)


def grades(r):
    out = ["name,score"]
    for n in "Ada Bo Chandra Dmitri Eve Fay Guillermo Hana Ivy Jo Kenji Lu".split():
        for _ in range(r.randint(1, 5)):
            out.append(f"{n},{r.choice([r.randint(50, 99), r.randint(50, 99) + 0.5, 'absent', r.randint(60, 90)])}")
    out += ["Max,absent", "Bea,73.5"]
    body = out[1:]; r.shuffle(body); out[1:] = body
    save("grades", "grades.csv", out)


if __name__ == "__main__":
    for i, f in enumerate((logs, ledger, deps, maze, spans, grades)):
        f(random.Random(100 + i))
