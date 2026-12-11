import re


def main():
    try:
        with open("commands.txt", encoding="utf-8") as f:
            data = f.read()
    except OSError:
        print("error: cannot read commands.txt")
        return

    lines = data.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    accounts = {}
    failed = 0

    def fail(n, reason):
        nonlocal failed
        failed += 1
        print(f"line {n}: {reason}".rstrip())

    def valid_amount(text):
        return re.fullmatch(r"[0-9]+", text) is not None and int(text) > 0

    for number, line in enumerate(lines, 1):
        parts = line.split()
        cmd = parts[0] if parts else ""

        def arg(i):
            return parts[i] if i < len(parts) else ""

        if cmd not in ("deposit", "withdraw", "transfer", "close"):
            fail(number, f"unknown command {cmd}")
            continue

        if cmd == "transfer":
            src, dst, amt_text = arg(1), arg(2), arg(3)
        elif cmd == "close":
            name = arg(1)
            amt_text = None
        else:
            name, amt_text = arg(1), arg(2)

        if amt_text is not None and not valid_amount(amt_text):
            fail(number, f"bad amount {amt_text}")
            continue

        if cmd == "deposit":
            amt = int(amt_text)
            accounts[name] = accounts.get(name, 0) + amt
        elif cmd == "withdraw":
            amt = int(amt_text)
            if name not in accounts:
                fail(number, f"no account {name}")
                continue
            if amt > accounts[name]:
                fail(number, f"{name} has only {accounts[name]}")
                continue
            accounts[name] -= amt
        elif cmd == "transfer":
            amt = int(amt_text)
            if src not in accounts:
                fail(number, f"no account {src}")
                continue
            if amt > accounts[src]:
                fail(number, f"{src} has only {accounts[src]}")
                continue
            accounts[src] -= amt
            accounts[dst] = accounts.get(dst, 0) + amt
        else:  # close
            if name not in accounts:
                fail(number, f"no account {name}")
                continue
            if accounts[name] != 0:
                fail(number, f"{name} is not empty")
                continue
            del accounts[name]

    for name in sorted(accounts):
        print(f"{name} {accounts[name]}")
    total = sum(accounts.values())
    print(f"total {total} failed {failed}")


main()
