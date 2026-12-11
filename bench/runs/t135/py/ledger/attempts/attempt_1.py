import re


AMOUNT = re.compile(r"[0-9]+")


def main():
    try:
        with open("commands.txt", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        print("error: cannot read commands.txt")
        return

    if text.endswith("\n"):
        text = text[:-1]
    lines = text.split("\n") if text != "" else []

    accounts = {}
    failed = 0
    out = []
    for n, raw in enumerate(lines, 1):
        parts = raw.split()
        if not parts:
            continue
        cmd = parts[0]
        err = None
        if cmd not in ("deposit", "withdraw", "transfer", "close"):
            err = f"unknown command {cmd}"
        else:
            if cmd == "transfer":
                amt_text = parts[3] if len(parts) > 3 else ""
            elif cmd == "close":
                amt_text = None
            else:
                amt_text = parts[2] if len(parts) > 2 else ""
            if amt_text is not None:
                if AMOUNT.fullmatch(amt_text) is None or int(amt_text) <= 0:
                    err = f"bad amount {amt_text}"

        if err is None:
            if cmd == "deposit":
                name = parts[1]
                amt = int(parts[2])
                accounts[name] = accounts.get(name, 0) + amt
            elif cmd == "withdraw":
                name = parts[1]
                amt = int(parts[2])
                if name not in accounts:
                    err = f"no account {name}"
                elif amt > accounts[name]:
                    err = f"{name} has only {accounts[name]}"
                else:
                    accounts[name] -= amt
            elif cmd == "transfer":
                src, dst = parts[1], parts[2]
                amt = int(parts[3])
                if src not in accounts:
                    err = f"no account {src}"
                elif amt > accounts[src]:
                    err = f"{src} has only {accounts[src]}"
                else:
                    accounts[src] -= amt
                    accounts[dst] = accounts.get(dst, 0) + amt
            else:
                name = parts[1] if len(parts) > 1 else ""
                if name not in accounts:
                    err = f"no account {name}"
                elif accounts[name] != 0:
                    err = f"{name} is not empty"
                else:
                    del accounts[name]

        if err is not None:
            failed += 1
            out.append(f"line {n}: {err}")

    for name in sorted(accounts):
        out.append(f"{name} {accounts[name]}")
    out.append(f"total {sum(accounts.values())} failed {failed}")
    print("\n".join(out))


main()
