from collections import Counter
KINDS = ["high card", "pair", "two pairs", "three", "straight", "flush", "full house", "four", "straight flush"]
def rate(cards):
    rs = sorted(("2 3 4 5 6 7 8 9 10 J Q K A".split().index(c[:-1]) + 2 for c in cards), reverse=True)
    if rs == [14, 5, 4, 3, 2]: rs = [5, 4, 3, 2, 1]
    n = Counter(rs)
    ranks = sorted(n, key=lambda r: (-n[r], -r))
    shape = sorted(n.values(), reverse=True)
    flush = len({c[-1] for c in cards}) == 1
    st = len(n) == 5 and rs[0] - rs[4] == 4
    k = (8 if flush and st else 7 if shape == [4, 1] else 6 if shape == [3, 2] else 5 if flush else 4 if st else
         3 if shape[0] == 3 else 2 if shape == [2, 2, 1] else 1 if shape[0] == 2 else 0)
    return k, ranks
wins = Counter()
for i, line in enumerate(open("hands.txt"), 1):
    hands = []
    for h in line.strip().split(" | "):
        p, cards = h.split(": ")
        wins[p] += 0
        hands.append((rate(cards.split()), p))
    best = max(h[0] for h in hands)
    names = sorted(p for r, p in hands if r == best)
    if len(names) == 1:
        wins[names[0]] += 1
        print(f"{i}: {names[0]} with {KINDS[best[0]]}")
    else:
        print(f"{i}: tie of {', '.join(names)} with {KINDS[best[0]]}")
print()
for p, n in sorted(wins.items(), key=lambda t: (-t[1], t[0])):
    print(f"{p:<6}{n:>3}")
