import re

HEADING = re.compile(r"^(#{1,3}) (.*)$")
BULLET = re.compile(r"^- (.*)$")
NUMBERED = re.compile(r"^\d+\. (.*)$")
HR = re.compile(r"^-{3,}$")
FENCE = "```"


def escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plain(text):
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r'<a href="\2">\1</a>', text)
    return text


def inline(text):
    text = escape(text)
    parts = re.split(r"`([^`]*)`", text)
    out = []
    for index, part in enumerate(parts):
        if index % 2 == 1:
            out.append(f"<code>{part}</code>")
        else:
            out.append(plain(part))
    return "".join(out)


def starts_block(line):
    if HEADING.match(line) or line.strip() == FENCE or HR.match(line.strip()):
        return True
    if line.startswith("- ") or NUMBERED.match(line) or line.startswith("> "):
        return True
    return False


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

    if line.strip() == FENCE:
        out.append("<pre>")
        i += 1
        while i < n and lines[i].strip() != FENCE:
            out.append(escape(lines[i]))
            i += 1
        out.append("</pre>")
        i += 1
        continue

    heading = HEADING.match(line)
    if heading:
        level = len(heading.group(1))
        out.append(f"<h{level}>{inline(heading.group(2).strip())}</h{level}>")
        i += 1
        continue

    if HR.match(line.strip()):
        out.append("<hr>")
        i += 1
        continue

    if line.startswith("- ") or NUMBERED.match(line):
        ordered = not line.startswith("- ")
        tag = "ol" if ordered else "ul"
        items = []
        while i < n:
            current = lines[i]
            if not ordered and BULLET.match(current):
                items.append(BULLET.match(current).group(1).strip())
            elif ordered and NUMBERED.match(current):
                items.append(NUMBERED.match(current).group(1).strip())
            elif current.startswith("  ") and current.strip() != "" and items:
                items[-1] += " " + current.strip()
            else:
                break
            i += 1
        out.append(f"<{tag}>")
        for item in items:
            out.append(f"<li>{inline(item)}</li>")
        out.append(f"</{tag}>")
        continue

    if line.startswith("> "):
        texts = []
        while i < n and lines[i].startswith("> "):
            texts.append(lines[i][2:].strip())
            i += 1
        out.append(f"<blockquote>{inline(' '.join(texts))}</blockquote>")
        continue

    texts = []
    while i < n and lines[i].strip() != "" and (not starts_block(lines[i]) or not texts):
        texts.append(lines[i].strip())
        i += 1
    out.append(f"<p>{inline(' '.join(texts))}</p>")

print("\n".join(out))
