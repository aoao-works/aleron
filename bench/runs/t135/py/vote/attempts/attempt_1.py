def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def main():
    ballots = []
    for raw in read_lines("ballots.txt"):
        names = [p.strip() for p in raw.split(">")]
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
        alive = candidates - eliminated
        counts = {c: 0 for c in alive}
        exhausted = 0
        for b in ballots:
            for n in b:
                if n not in eliminated:
                    counts[n] += 1
                    break
            else:
                exhausted += 1

        ranking = sorted(counts, key=lambda c: (-counts[c], c))
        cells = ", ".join(f"{c} {counts[c]}" for c in ranking)
        print(f"round {k}: {cells} exhausted {exhausted}")

        if not ranking:
            break
        total = sum(counts.values())
        top = ranking[0]
        if len(ranking) == 1 or counts[top] * 2 > total:
            print(f"winner {top} in round {k}")
            break

        low = min(counts.values())
        lowest = max(c for c in ranking if counts[c] == low)
        eliminated.add(lowest)


main()
