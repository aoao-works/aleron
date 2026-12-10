import re
from collections import Counter

RANKS = {"J": 11, "Q": 12, "K": 13, "A": 14}
KINDS = {
    8: "straight flush",
    7: "four",
    6: "full house",
    5: "flush",
    4: "straight",
    3: "three",
    2: "two pairs",
    1: "pair",
    0: "high card",
}


def card_rank(tok):
    r = tok[:-1]
    if r in RANKS:
        return RANKS[r]
    return int(r)


def score(cards):
    ranks = [card_rank(c) for c in cards]
    suits = [c[-1] for c in cards]
    cnt = Counter(ranks)
    ordered = sorted(cnt, key=lambda r: (-cnt[r], -r))
    uniq = set(ranks)
    flush = len(set(suits)) == 1
    straight = False
    high = 0
    if len(uniq) == 5:
        if max(uniq) - min(uniq) == 4:
            straight = True
            high = max(uniq)
        elif uniq == {14, 2, 3, 4, 5}:
            straight = True
            high = 5
    counts = sorted(cnt.values(), reverse=True)
    if straight and flush:
        return (8, high)
    if counts[0] == 4:
        return (7,) + tuple(ordered)
    if counts[:2] == [3, 2]:
        return (6,) + tuple(ordered)
    if flush:
        return (5,) + tuple(ordered)
    if straight:
        return (4, high)
    if counts[0] == 3:
        return (3,) + tuple(ordered)
    if counts[:2] == [2, 2]:
        return (2,) + tuple(ordered)
    if counts[0] == 2:
        return (1,) + tuple(ordered)
    return (0,) + tuple(ordered)


def main():
    wins = {}
    out = []
    game_no = 0
    with open("hands.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    games = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        games.append(line)
        for hand in re.split(r"\s*\|\s*", line):
            name = hand.split(":", 1)[0].strip()
            wins.setdefault(name, 0)
    for line in games:
        game_no += 1
        scores = {}
        for hand in re.split(r"\s*\|\s*", line):
            name, cards = hand.split(":", 1)
            scores[name.strip()] = score(cards.split())
        best = max(scores.values())
        winners = sorted(n for n, s in scores.items() if s == best)
        kind = KINDS[best[0]]
        if len(winners) == 1:
            out.append(f"{game_no}: {winners[0]} with {kind}")
            wins[winners[0]] += 1
        else:
            out.append(f"{game_no}: tie of {', '.join(winners)} with {kind}")
    out.append("")
    for name, w in sorted(wins.items(), key=lambda kv: (-kv[1], kv[0])):
        out.append(f"{name:<6}{w:>3}")
    print("\n".join(out))


main()
