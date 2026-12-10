import re

HEADING = re.compile(r"(#{1,3}) (.*)$")
OL = re.compile(r"(\d+)\. (.*)$")
HR = re.compile(r"-{3,}")


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text):
    out = []
    for idx, seg in enumerate(re.split(r"`([^`]*)`", text)):
        if idx % 2 == 1:
            out.append("<code>" + esc(seg) + "</code>")
        else:
            s = esc(seg)
            s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
            s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
            s = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r'<a href="\2">\1</a>', s)
            out.append(s)
    return "".join(out)


def is_block_start(line):
    if line.rstrip() == "```":
        return True
    if HEADING.match(line):
        return True
    if HR.fullmatch(line.rstrip()):
        return True
    if line.startswith("> ") or line.startswith("- "):
        return True
    if OL.match(line):
        return True
    return False


def main():
    with open("doc.md", encoding="utf-8") as f:
        lines = [l.rstrip("\r") for l in f.read().split("\n")]
    n = len(lines)
    out = []
    i = 0
    while i < n:
        line = lines[i]
        if line.strip() == "":
            i += 1
            continue

        if line.rstrip() == "```":
            out.append("<pre>")
            i += 1
            while i < n and lines[i].rstrip() != "```":
                out.append(esc(lines[i]))
                i += 1
            out.append("</pre>")
            i += 1
            continue

        m = HEADING.match(line)
        if m:
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{inline(m.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        if HR.fullmatch(line.rstrip()):
            out.append("<hr>")
            i += 1
            continue

        if line.startswith("> "):
            parts = []
            while i < n and lines[i].startswith("> "):
                parts.append(lines[i][2:].strip())
                i += 1
            out.append("<blockquote>" + inline(" ".join(parts)) + "</blockquote>")
            continue

        if line.startswith("- ") or OL.match(line):
            kind = "ul" if line.startswith("- ") else "ol"
            items = []
            while i < n:
                l = lines[i]
                if kind == "ul" and l.startswith("- "):
                    items.append([l[2:].strip()])
                elif kind == "ol" and OL.match(l):
                    items.append([OL.match(l).group(2).strip()])
                elif l.startswith("  ") and l.strip() and items:
                    items[-1].append(l.strip())
                else:
                    break
                i += 1
            out.append(f"<{kind}>")
            for item in items:
                out.append(f"<li>{inline(' '.join(item))}</li>")
            out.append(f"</{kind}>")
            continue

        para = []
        while i < n:
            l = lines[i]
            if l.strip() == "" or is_block_start(l):
                break
            para.append(l.strip())
            i += 1
        out.append(f"<p>{inline(' '.join(para))}</p>")

    print("\n".join(out))


main()
