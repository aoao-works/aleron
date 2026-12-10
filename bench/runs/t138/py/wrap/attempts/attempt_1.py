from collections import Counter


def main():
    with open("text.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    paras = []
    cur = []
    for line in lines:
        if line.strip() == "":
            if cur:
                paras.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        paras.append(cur)

    out = []
    cnt = Counter()
    all_words = []
    number = 0
    for pi, para in enumerate(paras):
        if pi > 0:
            out.append("")
        words = " ".join(para).split()
        result = []
        row = []
        length = 0
        for w in words:
            if not row:
                row = [w]
                length = len(w)
            elif length + 1 + len(w) <= 40:
                row.append(w)
                length += 1 + len(w)
            else:
                result.append(" ".join(row))
                row = [w]
                length = len(w)
        if row:
            result.append(" ".join(row))
        for text in result:
            number += 1
            out.append(f"{number:>3} | {text}")
        for w in words:
            c = w.replace(".", "").replace(",", "").replace(";", "").lower()
            if c:
                cnt[c] += 1
                all_words.append(c)

    out.append("")
    top = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    for w, c in top:
        out.append(f"{w} {c}")
    best = sorted(set(all_words), key=lambda w: (-len(w), w))[0]
    out.append(f"longest {best}")
    print("\n".join(out))


main()
