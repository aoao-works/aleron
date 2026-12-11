import re

AMOUNT_RE = re.compile(r"[0-9]+")
COMMANDS = {"deposit": 3, "withdraw": 3, "transfer": 4, "close": 2}


def main():
    try:
        with open("commands.txt", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError as e:
        print("error: cannot read commands.txt (%s)" % e.strerror)
        return

    balances = {}
    failed = 0

    def fail(n, reason):
        nonlocal failed
        failed += 1
        print("line %d: %s" % (n, reason))

    for n, line in enumerate(lines, 1):
        parts = line.split()
        cmd = parts[0] if parts else ""
        if cmd not in COMMANDS:
            fail(n, "unknown command %s" % cmd)
            continue
        args = parts[1:]
        if len(args) != COMMANDS[cmd] - 1:
            fail(n, "unknown command %s" % cmd)
            continue

        if cmd == "close":
            name = args[0]
            if name not in balances:
                fail(n, "no account %s" % name)
            elif balances[name] != 0:
                fail(n, "%s is not empty" % name)
            else:
                del balances[name]
            continue

        if cmd == "transfer":
            src, dst, amt_text = args
        else:
            name, amt_text = args
            src = name

        if not (AMOUNT_RE.fullmatch(amt_text) and int(amt_text) > 0):
            fail(n, "bad amount %s" % amt_text)
            continue
        amount = int(amt_text)

        if cmd == "deposit":
            balances[name] = balances.get(name, 0) + amount
        elif cmd == "withdraw":
            if name not in balances:
                fail(n, "no account %s" % name)
            elif amount > balances[name]:
                fail(n, "%s has only %d" % (name, balances[name]))
            else:
                balances[name] -= amount
        else:  # transfer
            if src not in balances:
                fail(n, "no account %s" % src)
            elif amount > balances[src]:
                fail(n, "%s has only %d" % (src, balances[src]))
            else:
                balances[src] -= amount
                balances[dst] = balances.get(dst, 0) + amount

    for name in sorted(balances):
        print("%s %d" % (name, balances[name]))
    print("total %d failed %d" % (sum(balances.values()), failed))


main()
