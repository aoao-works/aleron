def main():
    with open('ballots.txt', encoding='utf-8') as f:
        lines = f.read().splitlines()

    ballots = []
    candidates = set()
    for line in lines:
        if not line.strip():
            continue
        names = line.split('>')
        ballots.append(names)
        candidates.update(names)

    eliminated = set()
    round_number = 0
    while True:
        round_number += 1
        remaining = candidates - eliminated
        counts = {name: 0 for name in remaining}
        exhausted = 0
        for ballot in ballots:
            choice = None
            for name in ballot:
                if name not in eliminated:
                    choice = name
                    break
            if choice is None:
                exhausted += 1
            else:
                counts[choice] += 1

        ordered = sorted(counts, key=lambda name: (-counts[name], name))
        parts = ', '.join(f'{name} {counts[name]}' for name in ordered)
        print(f'round {round_number}: {parts} exhausted {exhausted}')

        total = sum(counts.values())
        top = ordered[0]
        if counts[top] * 2 > total:
            print(f'winner {top} in round {round_number}')
            break

        fewest = min(counts.values())
        loser = max(name for name in ordered if counts[name] == fewest)
        eliminated.add(loser)


main()
