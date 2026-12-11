from collections import Counter

RANKS = {"J": 11, "Q": 12, "K": 13, "A": 14}
KINDS = ["high card", "pair", "two pairs", "three", "straight", "flush",
         "full house", "four", "straight flush"]


def parse_card(card):
    rank_s, suit = card[:-1], card[-1]
    rank = RANKS[rank_s] if rank_s in RANKS else int(rank_s)
    return rank, suit


def score(cards):
    parsed = [parse_card(c) for c in cards]
    ranks = [r for r, _ in parsed]
    suits = {s for _, s in parsed}
    counts = Counter(ranks)
    # ranks ordered by (count, rank) descending: the tie-break order
    order = sorted(counts, key=lambda r: (counts[r], r), reverse=True)
    freq = sorted(counts.values(), reverse=True)

    straight_high = None
    distinct = set(ranks)
    if len(distinct) == 5:
        if max(distinct) - min(distinct) == 4:
            straight_high = max(distinct)
        elif distinct == {14, 2, 3, 4, 5}:
            straight_high = 5
    flush = len(suits) == 1

    if straight_high is not None and flush:
        return (8, [straight_high])
    if freq[0] == 4:
        return (7, order)
    if freq == [3, 2]:
        return (6, order)
    if flush:
        return (5, order)
    if straight_high is not None:
        return (4, [straight_high])
    if freq[0] == 3:
        return (3, order)
    if freq[0] == 2 and freq[1] == 2:
        return (2, order)
    if freq[0] == 2:
        return (1, order)
    return (0, order)


def main():
    games = []
    with open("hands.txt", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line:
                games.append(line)

    wins = {}
    lines = []
    for n, game in enumerate(games, 1):
        hands = {}
        for part in game.split(" | "):
            name, _, cards = part.partition(":")
            name = name.strip()
            hands[name] = score(cards.split())
        for name in hands:
            wins.setdefault(name, 0)
        best = max(hands.values())
        winners = sorted(name for name, s in hands.items() if s == best)
        kind = KINDS[best[0]]
        if len(winners) == 1:
            lines.append(f"{n}: {winners[0]} with {kind}")
            wins[winners[0]] += 1
        else:
            lines.append(f"{n}: tie of {', '.join(winners)} with {kind}")

    lines.append("")
    standing = sorted(wins.items(), key=lambda kv: (-kv[1], kv[0]))
    for name, w in standing:
        lines.append(f"{name:<6}{w:>3}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
