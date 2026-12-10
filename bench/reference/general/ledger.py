accounts, failed = {}, 0


def amount(s):
    try:
        n = int(s)
    except ValueError:
        n = 0
    if n <= 0:
        raise ValueError(f"bad amount {s}")
    return n


def run(words):
    cmd = words[0] if words else ""
    if cmd not in ("deposit", "withdraw", "transfer", "close"):
        raise ValueError(f"unknown command {cmd}")
    n = amount(words[-1]) if cmd != "close" else 0
    name = words[1]
    if cmd == "deposit":
        accounts[name] = accounts.get(name, 0) + n
        return
    if name not in accounts:
        raise ValueError(f"no account {name}")
    if cmd == "close":
        if accounts[name] != 0:
            raise ValueError(f"{name} is not empty")
        del accounts[name]
        return
    if accounts[name] < n:
        raise ValueError(f"{name} has only {accounts[name]}")
    accounts[name] -= n
    if cmd == "transfer":
        accounts[words[2]] = accounts.get(words[2], 0) + n


for i, line in enumerate(open("commands.txt", encoding="utf-8").read().splitlines(), 1):
    try:
        run(line.split())
    except ValueError as e:
        failed += 1
        print(f"line {i}: {e}")
for k in sorted(accounts):
    print(k, accounts[k])
print(f"total {sum(accounts.values())} failed {failed}")
