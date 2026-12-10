from collections import Counter


def norm(word):
    return word.replace(".", "").replace(",", "").replace(";", "").lower()


def main():
    paras = []
    words = []
    with open("text.txt", encoding="utf-8") as f:
        for raw in f:
            if raw.strip():
                words.extend(raw.split())
            else:
                if words:
                    paras.append(words)
                    words = []
    if words:
        paras.append(words)

    out = []
    n = 0
    for pi, pwords in enumerate(paras):
        if pi:
            out.append("")
        lines = []
        line = ""
        for w in pwords:
            if not line:
                line = w
            elif len(line) + 1 + len(w) <= 40:
                line += " " + w
            else:
                lines.append(line)
                line = w
        if line:
            lines.append(line)
        for ln in lines:
            n += 1
            out.append(f"{n:>3}| {ln}")

    cnt = Counter()
    for pwords in paras:
        for w in pwords:
            k = norm(w)
            if k:
                cnt[k] += 1
    out.append("")
    for k, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]:
        out.append(f"{k} {c}")
    if cnt:
        longest = min(cnt, key=lambda k: (-len(k), k))
        out.append(f"longest {longest}")
    print("\n".join(out))


main()
