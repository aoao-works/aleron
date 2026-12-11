paras, cur = [], []
for line in open("text.txt").read().splitlines() + [""]:
    if line.strip():
        cur += line.split()
    elif cur:
        paras.append(cur)
        cur = []
k = 0
for i, p in enumerate(paras):
    if i:
        print()
    line = ""
    for word in p + [None]:
        if word is not None and (not line or len(line) + 1 + len(word) <= 40):
            line = word if not line else line + " " + word
            continue
        k += 1
        print(f"{k:>3}| {line}")
        line = word
print()
count = {}
for p in paras:
    for word in p:
        word = "".join(c for c in word if c not in ".,;").lower()
        count[word] = count.get(word, 0) + 1
for word in sorted(count, key=lambda x: (-count[x], x))[:5]:
    print(word, count[word])
print("longest", min(count, key=lambda x: (-len(x), x)))
