import re

HEADING = re.compile(r"^(#{1,3}) (.*)$")
ORDERED = re.compile(r"^\d+\. (.*)$")
RULE = re.compile(r"^-{3,}$")


def escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text):
    text = escape(text)
    parts = re.split(r"(`[^`]*`)", text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append("<code>" + part[1:-1] + "</code>")
        else:
            part = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", part)
            part = re.sub(r"\*(.+?)\*", r"<i>\1</i>", part)
            part = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r'<a href="\2">\1</a>', part)
            out.append(part)
    return "".join(out)


def starts_block(line):
    return bool(
        HEADING.match(line)
        or line.startswith("- ")
        or ORDERED.match(line)
        or line.startswith("> ")
        or line.strip() == "```"
        or RULE.match(line.strip())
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

    if line.strip() == "```":
        out.append("<pre>")
        i += 1
        while i < n and lines[i].strip() != "```":
            out.append(escape(lines[i]))
            i += 1
        out.append("</pre>")
        i += 1
        continue

    m = HEADING.match(line)
    if m:
        level = len(m.group(1))
        out.append(f"<h{level}>{inline(m.group(2).strip())}</h{level}>")
        i += 1
        continue

    if RULE.match(line.strip()):
        out.append("<hr>")
        i += 1
        continue

    if line.startswith("- ") or ORDERED.match(line):
        ordered = not line.startswith("- ")
        items = []
        while i < n:
            cur = lines[i]
            if not ordered and cur.startswith("- "):
                items.append(cur[2:].strip())
            elif ordered and ORDERED.match(cur):
                items.append(ORDERED.match(cur).group(1).strip())
            elif cur.startswith("  ") and cur.strip() != "" and items:
                items[-1] += " " + cur.strip()
            else:
                break
            i += 1
        out.append("<ol>" if ordered else "<ul>")
        for item in items:
            out.append(f"<li>{inline(item)}</li>")
        out.append("</ol>" if ordered else "</ul>")
        continue

    if line.startswith("> "):
        parts = []
        while i < n and lines[i].startswith("> "):
            parts.append(lines[i][2:].strip())
            i += 1
        out.append(f"<blockquote>{inline(' '.join(parts))}</blockquote>")
        continue

    para = []
    while i < n and lines[i].strip() != "" and not starts_block(lines[i]):
        para.append(lines[i].strip())
        i += 1
    out.append(f"<p>{inline(' '.join(para))}</p>")

print("\n".join(out))
