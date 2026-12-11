"""Data of the held-out general tasks (bench/tasks/{stock,vote,calc,life,queue,wrap}.md), written once. They were made
after the language and the guide of run t112, so nothing in those was designed with them in view."""
import random

from make_task_data import save


def stock(r):
    out, items = ["item,kind,qty,price"], ["bolt", "cable", "drill", "fuse", "glue"]
    for i in range(90):
        kind = "buy" if i < 8 else r.choice(["buy", "sell", "sell"])
        out.append(f"{r.choice(items)},{kind},{r.randint(1, 30)},{r.randint(100, 2500) / 100:.2f}")
    save("stock", "moves.csv", out)


def vote(r):
    names, weights = ["Ito", "Kim", "Lopez", "Moss", "Novak"], [5, 6, 4, 3, 2]
    out = []
    for _ in range(97):
        left = list(zip(names, weights))
        picks = []
        for _ in range(r.randint(1, 5)):
            n, w = r.choices(left, [x[1] for x in left])[0]
            left.remove((n, w))
            picks.append(n)
        out.append(">".join(picks))
    save("vote", "ballots.txt", out)


def calc(r):
    def e(d):
        if d == 0 or r.random() < 0.2:
            return str(r.randint(0, 20))
        k = r.random()
        if k < 0.25:
            return f"({e(d - 1)})"
        if k < 0.33:
            return f"-{e(d - 1)}"
        sp = r.choice(["", " "])
        return f"{e(d - 1)}{sp}{r.choice('+-*/')}{sp}{e(d - 1)}"
    out = [e(4) for _ in range(30)]
    out += ["1 +", "(2 * 3", "4 5", "7 / (3 - 3)", "", "2 ** 3", ")", "10 - 4 - 3", "-(2 + 3) * -2", "7 / -2", "a + 1"]
    r.shuffle(out)
    save("calc", "exprs.txt", [x for x in out])


def life(r):
    save("life", "grid.txt", ["".join("#" if r.random() < 0.3 else "." for _ in range(16)) for _ in range(12)])


def queue(r):
    t, out = 0, []
    for i in range(40):
        t += r.choice([0, 0, 1, 1, 2, 3, 5])
        out.append(f"{t} {r.randint(1, 12)} job{i:02}")
    r.shuffle(out)
    save("queue", "jobs.txt", out)


def wrap(r):
    words = ("the a river stone light of and under window quiet garden, moving slowly; before after it's winter. "
             "morning bright letter paper-thin carried home again across old bridges to the sea").split()
    out = []
    for p in range(4):
        n = r.randint(20, 60)
        text = [r.choice(words) for _ in range(n)]
        k = 0
        while k < n:
            step = r.randint(3, 14)
            out.append(" ".join(text[k:k + step]))
            k += step
        out += [""] * r.choice([1, 2])
    save("wrap", "text.txt", out[:-1])


for i, f in enumerate((stock, vote, calc, life, queue, wrap)):
    f(random.Random(500 + i))
