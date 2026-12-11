ballots = [line.split(">") for line in open("ballots.txt").read().splitlines()]
left = sorted({n for b in ballots for n in b})
k = 0
while True:
    k += 1
    votes, out = {n: 0 for n in left}, 0
    for b in ballots:
        n = next((n for n in b if n in votes), None)
        if n is None:
            out += 1
        else:
            votes[n] += 1
    order = sorted(left, key=lambda n: (-votes[n], n))
    print(f"round {k}: " + ", ".join(f"{n} {votes[n]}" for n in order) + f" exhausted {out}")
    if votes[order[0]] * 2 > len(ballots) - out:
        print(f"winner {order[0]} in round {k}")
        break
    left.remove(order[-1])
