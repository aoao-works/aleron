def main():
    with open("ballots.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    ballots = [line.split(">") for line in lines if line.strip()]
    names = {name for ballot in ballots for name in ballot}
    eliminated = set()
    round_number = 0

    while True:
        round_number += 1
        candidates = [name for name in names if name not in eliminated]
        counts = {name: 0 for name in candidates}
        exhausted = 0
        for ballot in ballots:
            for name in ballot:
                if name not in eliminated:
                    counts[name] += 1
                    break
            else:
                exhausted += 1

        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        summary = ", ".join(f"{name} {votes}" for name, votes in ordered)
        print(f"round {round_number}: {summary} exhausted {exhausted}")

        total = sum(counts.values())
        leader, leader_votes = ordered[0]
        if leader_votes * 2 > total or len(ordered) == 1:
            print(f"winner {leader} in round {round_number}")
            return

        fewest = min(counts.values())
        loser = max(name for name in counts if counts[name] == fewest)
        eliminated.add(loser)


main()
