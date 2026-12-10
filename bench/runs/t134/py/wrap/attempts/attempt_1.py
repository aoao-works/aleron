from collections import Counter


def wrap(words):
    lines = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= 40:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def main():
    paras = []
    cur = []
    with open('text.txt') as f:
        for line in f.read().splitlines():
            if line.strip() == "":
                if cur:
                    paras.append(cur)
                    cur = []
            else:
                cur.extend(line.split())
    if cur:
        paras.append(cur)

    out = []
    n = 0
    all_words = []
    for pi, para in enumerate(paras):
        if pi > 0:
            out.append("")
        for ln in wrap(para):
            n += 1
            out.append(f"{n:>3} | {ln}")
        for w in para:
            p = w.replace('.', '').replace(',', '').replace(';', '').lower()
            if p:
                all_words.append(p)

    out.append("")
    cnt = Counter(all_words)
    top = sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:5]
    for word, c in top:
        out.append(f"{word} {c}")
    longest = sorted(cnt, key=lambda w: (-len(w), w))[0]
    out.append(f"longest {longest}")
    print("\n".join(out))


main()
