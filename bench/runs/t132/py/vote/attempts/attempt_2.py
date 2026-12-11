def main():
    with open("ballots.txt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    ballots = [[n.strip() for n in line.split(">") if n.strip()] for line in lines]
    candidates = set()
    for b in ballots:
        candidates.update(b)

    eliminated = set()
    round_no = 0
    while True:
        round_no += 1
        votes = {c: 0 for c in candidates if c not in eliminated}
        exhausted = 0
        for b in ballots:
            for name in b:
                if name not in eliminated:
                    votes[name] += 1
                    break
            else:
                exhausted += 1

        ordered = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
        listing = ", ".join(f"{name} {v}" for name, v in ordered)
        print(f"round {round_no}: {listing}, exhausted {exhausted}")

        total = sum(votes.values())
        if ordered and 2 * ordered[0][1] > total:
            print(f"winner {ordered[0][0]} in round {round_no}")
            return
        if len(votes) <= 1:
            print(f"winner {ordered[0][0]} in round {round_no}")
            return

        fewest = min(votes.values())
        loser = max(name for name, v in votes.items() if v == fewest)
        eliminated.add(loser)


main()
