import sys


def count_words(text):
    counts = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts


try:
    with open("words.txt", encoding="utf-8") as f:
        text = f.read()
except OSError as e:
    print(f"error: {e}")
    sys.exit(1)
counts = count_words(text)
top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
for w, n in top:
    print(f"{w} {n}")
print(f"distinct={len(counts)}")
