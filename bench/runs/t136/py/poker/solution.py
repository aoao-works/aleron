from collections import Counter

RANKS = {"J": 11, "Q": 12, "K": 13, "A": 14}


def rank_of(card):
    r = card[:-1]
    return RANKS[r] if r in RANKS else int(r)


def evaluate(cards):
    ranks = [rank_of(c) for c in cards]
    suits = [c[-1] for c in cards]
    cnt = Counter(ranks)
    groups = sorted(cnt.items(), key=lambda kv: (-kv[1], -kv[0]))
    shape = [n for _, n in groups]
    flush = len(set(suits)) == 1
    straight = False
    high = 0
    if len(cnt) == 5:
        if max(ranks) - min(ranks) == 4:
            straight, high = True, max(ranks)
        elif set(ranks) == {14, 2, 3, 4, 5}:
            straight, high = True, 5
    if straight and flush:
        cat, kind = 8, "straight flush"
    elif shape == [4, 1]:
        cat, kind = 7, "four"
    elif shape == [3, 2]:
        cat, kind = 6, "full house"
    elif flush:
        cat, kind = 5, "flush"
    elif straight:
        cat, kind = 4, "straight"
    elif shape == [3, 1, 1]:
        cat, kind = 3, "three"
    elif shape == [2, 2, 1]:
        cat, kind = 2, "two pairs"
    elif shape == [2, 1, 1, 1]:
        cat, kind = 1, "pair"
    else:
        cat, kind = 0, "high card"
    if straight:
        key = (cat, (high,))
    else:
        key = (cat, tuple(r for r, _ in groups))
    return key, kind


games = []
with open("hands.txt") as f:
    for line in f.read().splitlines():
        if not line.strip():
            continue
        hands = []
        for part in line.split(" | "):
            name, cards = part.split(": ", 1)
            hands.append((name.strip(), cards.split()))
        games.append(hands)

wins = {}
out = []
for gi, hands in enumerate(games, 1):
    res = []
    for name, cards in hands:
        wins.setdefault(name, 0)
        res.append((name, evaluate(cards)))
    best = max(k for _, (k, _kind) in res)
    winners = [(n, kind) for n, (k, kind) in res if k == best]
    names = sorted(n for n, _ in winners)
    kind = winners[0][1]
    if len(names) == 1:
        out.append(f"{gi}: {names[0]} with {kind}")
        wins[names[0]] += 1
    else:
        out.append(f"{gi}: tie of {', '.join(names)} with {kind}")

out.append("")
for n in sorted(wins, key=lambda n: (-wins[n], n)):
    out.append(f"{n:<6}{wins[n]:>3}")
print("\n".join(out))
