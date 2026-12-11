from collections import Counter

NAMES = ["high card", "pair", "two pairs", "three", "straight",
         "flush", "full house", "four", "straight flush"]
FACE = {"J": 11, "Q": 12, "K": 13, "A": 14}


def rank_of(text):
    if text in FACE:
        return FACE[text]
    return int(text)


def evaluate(cards):
    ranks = [rank_of(c[:-1]) for c in cards]
    suits = [c[-1] for c in cards]
    counts = Counter(ranks)
    groups = sorted(counts.items(), key=lambda kv: (-kv[1], -kv[0]))
    pattern = [c for _, c in groups]
    tb = tuple(r for r, _ in groups)
    flush = len(set(suits)) == 1
    straight = False
    high = 0
    if len(counts) == 5:
        if max(ranks) - min(ranks) == 4:
            straight = True
            high = max(ranks)
        elif set(ranks) == {14, 2, 3, 4, 5}:
            straight = True
            high = 5
    if straight and flush:
        cat = 8
        tb = (high,)
    elif pattern == [4, 1]:
        cat = 7
    elif pattern == [3, 2]:
        cat = 6
    elif flush:
        cat = 5
    elif straight:
        cat = 4
        tb = (high,)
    elif pattern == [3, 1, 1]:
        cat = 3
    elif pattern == [2, 2, 1]:
        cat = 2
    elif pattern == [2, 1, 1, 1]:
        cat = 1
    else:
        cat = 0
    return (cat, tb), NAMES[cat]


def main():
    wins = {}
    out = []
    game_no = 0
    with open("hands.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for line in lines:
        if not line.strip():
            continue
        game_no += 1
        scores = {}
        kinds = {}
        for part in line.strip().split(" | "):
            name, _, cards_text = part.partition(":")
            name = name.strip()
            cards = cards_text.split()
            score, kind = evaluate(cards)
            scores[name] = score
            kinds[name] = kind
            wins.setdefault(name, 0)
        best = max(scores.values())
        winners = sorted(p for p in scores if scores[p] == best)
        kind = kinds[winners[0]]
        if len(winners) == 1:
            wins[winners[0]] += 1
            out.append(f"{game_no}: {winners[0]} with {kind}")
        else:
            out.append(f"{game_no}: tie of {', '.join(winners)} with {kind}")
    out.append("")
    for p in sorted(wins, key=lambda p: (-wins[p], p)):
        out.append(f"{p:<6}{wins[p]:>3}")
    print("\n".join(out))


main()
