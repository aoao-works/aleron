from collections import Counter


def main():
    with open("text.txt", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()

    # Split into paragraphs at runs of blank lines.
    paras = []
    cur_lines = []
    for line in lines:
        if line.strip() == "":
            if cur_lines:
                paras.append(cur_lines)
                cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines:
        paras.append(cur_lines)

    out = []
    counts = Counter()
    all_words = []
    n = 0
    for p_index, para in enumerate(paras):
        words = " ".join(para).split()
        for w in words:
            key = w.replace(".", "").replace(",", "").replace(";", "").lower()
            if key:
                counts[key] += 1
                all_words.append(key)

        if p_index > 0:
            out.append("")

        filled = []
        cur = ""
        for w in words:
            if cur == "":
                cur = w
            elif len(cur) + 1 + len(w) <= 40:
                cur += " " + w
            else:
                filled.append(cur)
                cur = w
        if cur:
            filled.append(cur)

        for text in filled:
            n += 1
            out.append(f"{n:>3}| {text}")

    out.append("")
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    for word, count in top:
        out.append(f"{word} {count}")

    longest = sorted(set(all_words), key=lambda w: (-len(w), w))[0]
    out.append(f"longest {longest}")

    print("\n".join(out))


if __name__ == "__main__":
    main()
