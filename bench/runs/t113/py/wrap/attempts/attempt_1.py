import sys
from collections import Counter

WIDTH = 40


def main():
    with open("text.txt", encoding="utf-8") as f:
        lines = f.read().replace("\r\n", "\n").split("\n")

    paras = []
    cur_words = []
    for line in lines:
        ws = line.split()
        if ws:
            cur_words.extend(ws)
        elif cur_words:
            paras.append(cur_words)
            cur_words = []
    if cur_words:
        paras.append(cur_words)

    out = []
    n = 0
    for pi, words in enumerate(paras):
        if pi > 0:
            out.append("")
        cur = ""
        filled = []
        for w in words:
            if cur == "":
                cur = w
            elif len(cur) + 1 + len(w) <= WIDTH:
                cur += " " + w
            else:
                filled.append(cur)
                cur = w
        if cur:
            filled.append(cur)
        for ln in filled:
            n += 1
            out.append(f"{n:>3}| {ln}")

    out.append("")

    keys = []
    for words in paras:
        for w in words:
            k = w.replace(".", "").replace(",", "").replace(";", "").lower()
            if k:
                keys.append(k)
    cnt = Counter(keys)
    top = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    for word, c in top:
        out.append(f"{word} {c}")

    longest = min(cnt.keys(), key=lambda k: (-len(k), k))
    out.append(f"longest {longest}")
    sys.stdout.write("\n".join(out) + "\n")


main()
