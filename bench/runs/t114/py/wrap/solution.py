from collections import Counter

WIDTH = 40


def main():
    with open("text.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    paragraphs = []
    current = []
    for line in lines:
        if line.strip() == "":
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line.split())
    if current:
        paragraphs.append(current)

    out = []
    number = 0
    all_words = []

    for p_index, para in enumerate(paragraphs):
        if p_index > 0:
            out.append("")
        words = [w for line_words in para for w in line_words]

        # greedy fill to WIDTH characters
        wrapped = []
        cur = ""
        for w in words:
            if cur == "":
                cur = w
            elif len(cur) + 1 + len(w) <= WIDTH:
                cur = cur + " " + w
            else:
                wrapped.append(cur)
                cur = w
        if cur != "":
            wrapped.append(cur)

        for text_line in wrapped:
            number += 1
            out.append(f"{number:>3}| {text_line}")

        for w in words:
            cleaned = w.replace(".", "").replace(",", "").replace(";", "").lower()
            if cleaned:
                all_words.append(cleaned)

    out.append("")
    counts = Counter(all_words)
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    for word, c in top:
        out.append(f"{word} {c}")

    longest = sorted(counts.keys(), key=lambda w: (-len(w), w))[0]
    out.append(f"longest {longest}")

    print("\n".join(out))


main()
