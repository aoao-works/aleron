import re

AMOUNT_RE = re.compile(r"[0-9]+")
COMMANDS = ("deposit", "withdraw", "transfer", "close")


def parse_amount(text):
    if not AMOUNT_RE.fullmatch(text):
        return None
    value = int(text)
    if value <= 0:
        return None
    return value


def main():
    try:
        with open("commands.txt", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        print("error: cannot read commands.txt")
        return

    balances = {}
    failed = 0

    for number, line in enumerate(lines, start=1):
        words = line.split()
        command = words[0] if words else ""
        args = words[1:]

        def arg(i):
            return args[i] if i < len(args) else ""

        reason = None
        if command not in COMMANDS:
            reason = f"unknown command {command}"

        elif command == "close":
            name = arg(0)
            if name not in balances:
                reason = f"no account {name}"
            elif balances[name] != 0:
                reason = f"{name} is not empty"
            else:
                del balances[name]

        elif command == "deposit":
            name = arg(0)
            amount = parse_amount(arg(1))
            if amount is None:
                reason = f"bad amount {arg(1)}"
            else:
                balances[name] = balances.get(name, 0) + amount

        elif command == "withdraw":
            name = arg(0)
            amount = parse_amount(arg(1))
            if amount is None:
                reason = f"bad amount {arg(1)}"
            elif name not in balances:
                reason = f"no account {name}"
            elif amount > balances[name]:
                reason = f"{name} has only {balances[name]}"
            else:
                balances[name] -= amount

        else:  # transfer
            source = arg(0)
            target = arg(1)
            amount = parse_amount(arg(2))
            if amount is None:
                reason = f"bad amount {arg(2)}"
            elif source not in balances:
                reason = f"no account {source}"
            elif amount > balances[source]:
                reason = f"{source} has only {balances[source]}"
            else:
                balances[source] -= amount
                balances[target] = balances.get(target, 0) + amount

        if reason is not None:
            failed += 1
            print(f"line {number}: {reason}")

    for name in sorted(balances):
        print(f"{name} {balances[name]}")
    total = sum(balances.values())
    print(f"total {total} failed {failed}")


main()
