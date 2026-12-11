import re


def text(s):
    out = []
    for i, part in enumerate(re.split(r"`([^`]*)`", s)):
        part = part.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        out.append(f"<code>{part}</code>" if i % 2 else part)
    keep = out[1::2]
    s = "\0".join(out[::2])
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    s = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r'<a href="\2">\1</a>', s)
    for k in keep:
        s = s.replace("\0", k, 1)
    return s


lines = open("doc.md", encoding="utf-8").read().split("\n")
out, para, items, kind, quote = [], [], [], "", []


def flush():
    global para, items, kind, quote
    if para:
        out.append("<p>" + text(" ".join(x.strip() for x in para)) + "</p>")
    if items:
        out.extend([f"<{kind}>", *(f"<li>{text(x)}</li>" for x in items), f"</{kind}>"])
    if quote:
        out.append("<blockquote>" + text(" ".join(quote)) + "</blockquote>")
    para, items, kind, quote = [], [], "", []


i = 0
while i < len(lines):
    s = lines[i]
    i += 1
    h = re.match(r"(#{1,3}) (.*)", s)
    li = re.match(r"(- |\d+\. )(.*)", s)
    if s.rstrip() == "```":
        flush()
        out.append("<pre>")
        while lines[i].rstrip() != "```":
            out.append(lines[i].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            i += 1
        i += 1
        out.append("</pre>")
    elif not s.strip():
        flush()
    elif h:
        flush()
        out.append(f"<h{len(h[1])}>{text(h[2].strip())}</h{len(h[1])}>")
    elif re.fullmatch(r"-{3,}", s):
        flush()
        out.append("<hr>")
    elif li:
        k = "ul" if li[1] == "- " else "ol"
        if kind != k:
            flush()
        kind = k
        items.append(li[2].strip())
    elif s.startswith("> "):
        if not quote:
            flush()
        quote.append(s[2:].strip())
    elif s.startswith("  ") and items:
        items[-1] += " " + s.strip()
    else:
        if not para:
            flush()
        para.append(s)
flush()
print("\n".join(out))
