import re


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt(text):
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r'<a href="\2">\1</a>', text)
    return text


def inline(text):
    parts = esc(text).split("`")
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            out.append("<code>" + part + "</code>")
        else:
            out.append(fmt(part))
    return "".join(out)


def starts_block(s):
    return (
        s == "```"
        or re.match(r"#{1,3} ", s) is not None
        or re.fullmatch(r"-{3,}", s) is not None
        or s.startswith("- ")
        or re.match(r"\d+\. ", s) is not None
        or s.startswith("> ")
    )


with open("doc.md", encoding="utf-8") as f:
    lines = f.read().splitlines()

out = []
i = 0
n = len(lines)
while i < n:
    line = lines[i]
    if line.strip() == "":
        i += 1
        continue

    if line == "```":
        out.append("<pre>")
        i += 1
        while i < n and lines[i] != "```":
            out.append(esc(lines[i]))
            i += 1
        out.append("</pre>")
        i += 1
        continue

    m = re.match(r"(#{1,3}) (.*)$", line)
    if m:
        level = len(m.group(1))
        out.append(f"<h{level}>{inline(m.group(2).strip())}</h{level}>")
        i += 1
        continue

    if re.fullmatch(r"-{3,}", line):
        out.append("<hr>")
        i += 1
        continue

    if line.startswith("- ") or re.match(r"\d+\. ", line):
        ordered = not line.startswith("- ")
        items = []
        while i < n:
            cur = lines[i]
            if not ordered and cur.startswith("- "):
                items.append(cur[2:].strip())
            elif ordered and re.match(r"\d+\. ", cur):
                items.append(re.match(r"\d+\. (.*)$", cur).group(1).strip())
            elif cur.startswith("  ") and cur.strip() and items:
                items[-1] += " " + cur.strip()
            else:
                break
            i += 1
        out.append("<ol>" if ordered else "<ul>")
        out.extend(f"<li>{inline(item)}</li>" for item in items)
        out.append("</ol>" if ordered else "</ul>")
        continue

    if line.startswith("> "):
        parts = []
        while i < n and lines[i].startswith("> "):
            parts.append(lines[i][2:].strip())
            i += 1
        out.append("<blockquote>" + inline(" ".join(parts)) + "</blockquote>")
        continue

    parts = [line.strip()]
    i += 1
    while i < n and lines[i].strip() != "" and not starts_block(lines[i]):
        parts.append(lines[i].strip())
        i += 1
    out.append("<p>" + inline(" ".join(parts)) + "</p>")

print("\n".join(out))
