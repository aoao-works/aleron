def main():
    ballots = []
    with open("ballots.txt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            names = [n.strip() for n in line.split(">")]
            names = [n for n in names if n]
            if names:
                ballots.append(names)

    candidates = set()
    for b in ballots:
        candidates.update(b)

    eliminated = set()
    k = 0
    while True:
        k += 1
        counts = {c: 0 for c in candidates if c not in eliminated}
        exhausted = 0
        for b in ballots:
            for n in b:
                if n not in eliminated:
                    counts[n] += 1
                    break
            else:
                exhausted += 1

        order = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        parts = ", ".join(f"{n} {v}" for n, v in order)
        print(f"round {k}: {parts}, exhausted {exhausted}")

        total = sum(counts.values())
        top_name, top_votes = order[0]
        if top_votes * 2 > total:
            print(f"winner {top_name} in round {k}")
            return

        min_votes = min(counts.values())
        loser = max(n for n, v in counts.items() if v == min_votes)
        eliminated.add(loser)


if __name__ == "__main__":
    main()
