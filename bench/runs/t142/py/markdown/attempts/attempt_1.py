import re


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text):
    parts = re.split(r"`([^`]*)`", esc(text))
    res = []
    for i, p in enumerate(parts):
        if i % 2:
            res.append("<code>" + p + "</code>")
        else:
            p = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", p)
            p = re.sub(r"\*(.+?)\*", r"<i>\1</i>", p)
            p = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r'<a href="\2">\1</a>', p)
            res.append(p)
    return "".join(res)


def main():
    with open("doc.md", encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f]

    out = []
    kind = None  # None, "p", "quote", "ul", "ol"
    buf = []     # paragraph lines, quote lines or list items of the open block
    in_fence = False

    def close():
        nonlocal kind
        if kind == "p":
            out.append("<p>" + inline(" ".join(buf)) + "</p>")
        elif kind == "quote":
            out.append("<blockquote>" + inline(" ".join(buf)) + "</blockquote>")
        elif kind in ("ul", "ol"):
            out.append("<" + kind + ">")
            for item in buf:
                out.append("<li>" + inline(item) + "</li>")
            out.append("</" + kind + ">")
        buf.clear()
        kind = None

    for line in lines:
        if in_fence:
            if line.strip() == "```":
                out.append("</pre>")
                in_fence = False
            else:
                out.append(esc(line))
            continue

        if line.strip() == "":
            close()
            continue

        if kind in ("ul", "ol") and line.startswith("  "):
            buf[-1] += " " + line.strip()
            continue

        if line.strip() == "```":
            close()
            out.append("<pre>")
            in_fence = True
            continue

        m = re.match(r"(#{1,3}) (.*)$", line)
        if m:
            close()
            level = len(m.group(1))
            out.append("<h%d>%s</h%d>" % (level, inline(m.group(2).strip()), level))
            continue

        if re.fullmatch(r"-{3,}", line.strip()):
            close()
            out.append("<hr>")
            continue

        if line.startswith("> "):
            new_kind, content = "quote", line[2:].strip()
        elif line.startswith("- "):
            new_kind, content = "ul", line[2:].strip()
        else:
            m2 = re.match(r"(\d+)\. (.*)$", line)
            if m2:
                new_kind, content = "ol", m2.group(2).strip()
            else:
                new_kind, content = "p", line.strip()

        if new_kind != kind:
            close()
            kind = new_kind
        buf.append(content)

    close()
    if in_fence:
        out.append("</pre>")

    print("\n".join(out))


main()
