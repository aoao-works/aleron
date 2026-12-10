paras = []
cur = []
with open("text.txt") as f:
    for line in f.read().splitlines():
        if line.strip():
            cur.append(line)
        elif cur:
            paras.append(cur)
            cur = []
if cur:
    paras.append(cur)


def fill(words):
    lines = []
    line = ""
    for w in words:
        if not line:
            line = w
        elif len(line) + 1 + len(w) <= 40:
            line += " " + w
        else:
            lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines


out = []
counts = {}
n = 0
for pi, p in enumerate(paras):
    if pi > 0:
        out.append("")
    words = " ".join(p).split()
    for w in words:
        k = w.replace(".", "").replace(",", "").replace(";", "").lower()
        if k:
            counts[k] = counts.get(k, 0) + 1
    for ln in fill(words):
        n += 1
        out.append(f"{n:>3}| {ln}")

out.append("")
for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]:
    out.append(f"{w} {c}")
longest = sorted(counts, key=lambda k: (-len(k), k))[0]
out.append(f"longest {longest}")
print("\n".join(out))
