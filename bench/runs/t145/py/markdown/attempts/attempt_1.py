import re


def escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text):
    text = escape(text)
    pieces = re.split(r"(`[^`]*`)", text)
    out = []
    for i, piece in enumerate(pieces):
        if i % 2 == 1:
            out.append("<code>" + piece[1:-1] + "</code>")
            continue
        piece = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", piece)
        piece = re.sub(r"\*(.+?)\*", r"<i>\1</i>", piece)
        piece = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r'<a href="\2">\1</a>', piece)
        out.append(piece)
    return "".join(out)


with open("doc.md", encoding="utf-8") as f:
    lines = f.read().splitlines()

html = []
cur = None  # None, or [kind, items]; kind is "p", "ul", "ol" or "quote"


def close():
    global cur
    if cur is None:
        return
    kind, items = cur
    if kind == "p":
        html.append("<p>" + inline(" ".join(items)) + "</p>")
    elif kind == "quote":
        html.append("<blockquote>" + inline(" ".join(items)) + "</blockquote>")
    else:
        tag = kind
        html.append(f"<{tag}>")
        for item in items:
            html.append("<li>" + inline(item) + "</li>")
        html.append(f"</{tag}>")
    cur = None


i = 0
while i < len(lines):
    line = lines[i]
    i += 1

    if line.strip() == "```":
        close()
        html.append("<pre>")
        while i < len(lines) and lines[i].strip() != "```":
            html.append(escape(lines[i]))
            i += 1
        i += 1  # skip the closing fence
        html.append("</pre>")
        continue

    if line.strip() == "":
        close()
        continue

    heading = re.match(r"(#{1,3}) (.*)$", line)
    if heading:
        close()
        level = len(heading.group(1))
        html.append(f"<h{level}>" + inline(heading.group(2).strip()) + f"</h{level}>")
        continue

    if re.fullmatch(r"-{3,}", line.strip()):
        close()
        html.append("<hr>")
        continue

    if line.startswith("> "):
        if cur is None or cur[0] != "quote":
            close()
            cur = ["quote", []]
        cur[1].append(line[2:].strip())
        continue

    if line.startswith("- ") or re.match(r"\d+\. ", line):
        kind = "ul" if line.startswith("- ") else "ol"
        text = line[2:] if kind == "ul" else re.sub(r"^\d+\. ", "", line)
        if cur is None or cur[0] != kind:
            close()
            cur = [kind, []]
        cur[1].append(text.strip())
        continue

    if line.startswith("  ") and cur is not None and cur[0] in ("ul", "ol"):
        cur[1][-1] = cur[1][-1] + " " + line.strip()
        continue

    if cur is None or cur[0] != "p":
        close()
        cur = ["p", []]
    cur[1].append(line.strip())

close()
print("\n".join(html))
