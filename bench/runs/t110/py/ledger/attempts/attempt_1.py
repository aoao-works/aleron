import re

WHOLE = re.compile(r"[0-9]+")


def main():
    try:
        with open("commands.txt", "r", encoding="utf-8") as f:
            lines = f.read().split("\n")
    except OSError as e:
        print(f"error: cannot read commands.txt: {e.strerror or e}")
        return

    if lines and lines[-1] == "":
        lines.pop()

    balances = {}
    failed = 0

    def fail(n, reason):
        nonlocal failed
        failed += 1
        print(f"line {n}: {reason}")

    def parse_amount(text):
        if WHOLE.fullmatch(text) is None:
            return None
        value = int(text)
        if value <= 0:
            return None
        return value

    for n, raw in enumerate(lines, 1):
        parts = raw.split()
        if not parts:
            # Blank line: not a command; line numbering still counts it.
            continue
        word = parts[0]
        args = parts[1:]

        if word == "deposit":
            name = args[0] if len(args) > 0 else ""
            text = args[1] if len(args) > 1 else ""
            amount = parse_amount(text)
            if amount is None:
                fail(n, f"bad amount {text}")
                continue
            balances[name] = balances.get(name, 0) + amount

        elif word == "withdraw":
            name = args[0] if len(args) > 0 else ""
            text = args[1] if len(args) > 1 else ""
            amount = parse_amount(text)
            if amount is None:
                fail(n, f"bad amount {text}")
                continue
            if name not in balances:
                fail(n, f"no account {name}")
                continue
            if amount > balances[name]:
                fail(n, f"{name} has only {balances[name]}")
                continue
            balances[name] -= amount

        elif word == "transfer":
            src = args[0] if len(args) > 0 else ""
            dst = args[1] if len(args) > 1 else ""
            text = args[2] if len(args) > 2 else ""
            amount = parse_amount(text)
            if amount is None:
                fail(n, f"bad amount {text}")
                continue
            if src not in balances:
                fail(n, f"no account {src}")
                continue
            if amount > balances[src]:
                fail(n, f"{src} has only {balances[src]}")
                continue
            balances[src] -= amount
            balances[dst] = balances.get(dst, 0) + amount

        elif word == "close":
            name = args[0] if len(args) > 0 else ""
            if name not in balances:
                fail(n, f"no account {name}")
                continue
            if balances[name] != 0:
                fail(n, f"{name} is not empty")
                continue
            del balances[name]

        else:
            fail(n, f"unknown command {word}")

    for name in sorted(balances):
        print(f"{name} {balances[name]}")
    total = sum(balances.values())
    print(f"total {total} failed {failed}")


if __name__ == "__main__":
    main()
