def main():
    with open("ballots.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    ballots = [[name for name in line.split(">")] for line in lines if line.strip() != ""]
    ballots = [[name for name in b if name != ""] for b in ballots]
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
            choice = None
            for name in b:
                if name not in eliminated:
                    choice = name
                    break
            if choice is None:
                exhausted += 1
            else:
                counts[choice] += 1

        order = sorted(counts, key=lambda c: (-counts[c], c))
        parts = ["%s %d" % (c, counts[c]) for c in order]
        print("round %d: %s exhausted %d" % (k, ", ".join(parts), exhausted))

        counted = sum(counts.values())
        top = order[0]
        if len(order) == 1 or counts[top] * 2 > counted:
            print("winner %s in round %d" % (top, k))
            return

        fewest = min(counts.values())
        loser = max(c for c in order if counts[c] == fewest)
        eliminated.add(loser)


main()
