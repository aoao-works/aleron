def main():
    with open('ballots.txt', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()

    ballots = []
    for line in lines:
        if not line.strip():
            continue
        ballots.append([name.strip() for name in line.split('>')])

    candidates = set()
    for ballot in ballots:
        candidates.update(ballot)

    eliminated = set()
    round_no = 0
    while True:
        round_no += 1
        remaining = [c for c in candidates if c not in eliminated]
        votes = {c: 0 for c in remaining}
        exhausted = 0
        for ballot in ballots:
            choice = next((name for name in ballot if name not in eliminated), None)
            if choice is None:
                exhausted += 1
            else:
                votes[choice] += 1

        order = sorted(remaining, key=lambda c: (-votes[c], c))
        counted = sum(votes.values())
        parts = ', '.join(f'{c} {votes[c]}' for c in order)
        print(f'round {round_no}: {parts}, exhausted {exhausted}'
              if order else f'round {round_no}: exhausted {exhausted}')

        if order and (votes[order[0]] * 2 > counted or len(order) == 1):
            print(f'winner {order[0]} in round {round_no}')
            return

        lowest = min(votes[c] for c in remaining)
        # Among the candidates with the fewest votes, eliminate the one later in the alphabet.
        eliminated.add(max(c for c in remaining if votes[c] == lowest))


main()
