from collections import Counter

RANK = {'J': 11, 'Q': 12, 'K': 13, 'A': 14}
KINDS = ['high card', 'pair', 'two pairs', 'three', 'straight', 'flush',
         'full house', 'four', 'straight flush']


def rank_of(s):
    if s in RANK:
        return RANK[s]
    return int(s)


def score(cards):
    ranks = []
    suits = []
    for c in cards:
        ranks.append(rank_of(c[:-1]))
        suits.append(c[-1])
    cnt = Counter(ranks)
    groups = sorted(cnt.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    shape = [c for _, c in groups]
    flush = len(set(suits)) == 1
    uniq = sorted(set(ranks))
    straight_high = None
    if len(uniq) == 5:
        if uniq[-1] - uniq[0] == 4:
            straight_high = uniq[-1]
        elif uniq == [2, 3, 4, 5, 14]:
            straight_high = 5
    if straight_high is not None and flush:
        cat = 'straight flush'
    elif shape == [4, 1]:
        cat = 'four'
    elif shape == [3, 2]:
        cat = 'full house'
    elif flush:
        cat = 'flush'
    elif straight_high is not None:
        cat = 'straight'
    elif shape == [3, 1, 1]:
        cat = 'three'
    elif shape == [2, 2, 1]:
        cat = 'two pairs'
    elif shape == [2, 1, 1, 1]:
        cat = 'pair'
    else:
        cat = 'high card'
    if cat in ('straight', 'straight flush'):
        key = (straight_high,)
    else:
        key = tuple(g[0] for g in groups)
    return (KINDS.index(cat), key), cat


def main():
    out = []
    wins = Counter()
    players = set()
    gi = 0
    for line in open('hands.txt', encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        gi += 1
        results = {}
        for part in line.split(' | '):
            name, cards = part.split(':', 1)
            name = name.strip()
            results[name] = score(cards.split())
        players.update(results)
        best = max(v[0] for v in results.values())
        winners = sorted(n for n, v in results.items() if v[0] == best)
        kind = results[winners[0]][1]
        if len(winners) == 1:
            out.append(f"{gi}: {winners[0]} with {kind}")
            wins[winners[0]] += 1
        else:
            out.append(f"{gi}: tie of {', '.join(winners)} with {kind}")
    out.append("")
    for p in sorted(players, key=lambda p: (-wins[p], p)):
        out.append(f"{p:<6}{wins[p]:>3}")
    print("\n".join(out))


main()
