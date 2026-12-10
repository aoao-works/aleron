import re
from collections import Counter

RANKS = {'J': 11, 'Q': 12, 'K': 13, 'A': 14}
KINDS = {
    8: 'straight flush',
    7: 'four',
    6: 'full house',
    5: 'flush',
    4: 'straight',
    3: 'three',
    2: 'two pairs',
    1: 'pair',
    0: 'high card',
}


def rank(card):
    r = card[:-1]
    if r in RANKS:
        return RANKS[r]
    return int(r)


def score(cards):
    ranks = [rank(c) for c in cards]
    suits = {c[-1] for c in cards}
    flush = len(suits) == 1
    cnt = Counter(ranks)
    ordered = sorted(cnt, key=lambda r: (-cnt[r], -r))
    counts = sorted(cnt.values(), reverse=True)
    high = None
    if len(cnt) == 5:
        rs = sorted(cnt)
        if rs[-1] - rs[0] == 4:
            high = rs[-1]
        elif rs == [2, 3, 4, 5, 14]:
            high = 5
    key = tuple(ordered)
    if high is not None and flush:
        cat = 8
        key = (high,)
    elif counts[0] == 4:
        cat = 7
    elif counts == [3, 2]:
        cat = 6
    elif flush:
        cat = 5
    elif high is not None:
        cat = 4
        key = (high,)
    elif counts[0] == 3:
        cat = 3
    elif counts[:2] == [2, 2]:
        cat = 2
    elif counts[0] == 2:
        cat = 1
    else:
        cat = 0
    return (cat, key)


wins = {}
out = []
idx = 0
with open('hands.txt') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        hands = []
        for part in re.split(r'\s*\|\s*', line):
            name, rest = part.split(':', 1)
            name = name.strip()
            cards = rest.split()
            wins.setdefault(name, 0)
            hands.append((name, score(cards)))
        best = max(s for _, s in hands)
        winners = [n for n, s in hands if s == best]
        kind = KINDS[best[0]]
        idx += 1
        if len(winners) == 1:
            out.append(f"{idx}: {winners[0]} with {kind}")
            wins[winners[0]] += 1
        else:
            out.append(f"{idx}: tie of {', '.join(sorted(winners))} with {kind}")

out.append("")
for name in sorted(wins, key=lambda n: (-wins[n], n)):
    out.append(f"{name:<6}{wins[name]:>3}")
print("\n".join(out))
