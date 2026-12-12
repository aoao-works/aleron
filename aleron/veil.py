"""Keys and passwords, as they look: not to be written into a program (E0708), and covered in what a program prints. And text that
no one sees but an AI reads: the characters that tag a text with another, and what a terminal obeys instead of showing it.

An AI reads the output of the programs that it runs. A settings file that a program prints, say while it looks for an error, would
hand the keys in it to the AI, to its provider and to every log on the way."""
import re

KEY = (r"\b(AKIA|ASIA)[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36}|\bgithub_pat_\w{50}|\bsk-(ant|proj|svcacct)-[\w-]{20}"
       r"|\bsk-[A-Za-z0-9]{40}|\bxox[abprs]-[A-Za-z0-9-]{20}|\bAIza[\w-]{35}|\bglpat-[\w-]{20}|\bhf_[A-Za-z0-9]{30}"
       r"|\bnpm_[A-Za-z0-9]{36}|\bpypi-AgE[\w-]{50}|\b[sr]k_live_\w{20}|\bSG\.[\w-]{20,}\.[\w-]{40}"
       r"|-----BEGIN ([A-Z]+ )?PRIVATE KEY-----\s*[\w\\]|\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10}")
STARTS = ("AKIA", "ASIA", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "sk-", "sk_live", "xox", "AIza", "glpat-", "hf_",
          "npm_", "pypi-", "rk_live", "SG.", "-----BEGIN", "eyJ")
# in a text that is printed: the whole of it, and the password in postgres://user:password@host
SHOWN = (KEY.replace(r"-----\s*[\w\\]", r"-----[^\0]+?(?:-----END|(?![^\0]))").replace("|\\b", "[\\w-]*|\\b")
         + r"[\w-]*|(?<=://)[^\s:@/]+:[^\s@/]{3,}(?=@)")
# in the bytes that are printed: letters that no font shows, as which instructions hide in a page or a file, and the commands of a
# terminal that are no colours (what the clipboard holds, the title of the window, where a link goes)
UNSEEN = (r"\xf3\xa0[\x80\x81][\x80-\xbf]|(?:\xf3\xa0[\x84-\x87][\x80-\xbf]|\xef\xb8[\x80-\x8f]){4,}|\xe2\x80[\xaa-\xae]|\xe2\x81[\xa6-\xa9]"
          r"|\x1b[\]P_^X][^\x07\x1b]*(?:\x07|\x1b\\)?")
# ... and in a program
UNSEEN_TEXT = "[\U000e0000-\U000e007f\u202a-\u202e\u2066-\u2069]|[\U000e0100-\U000e01ef\ufe00-\ufe0f]{4,}"


def unseen(src: str):
    """Where the first character is that nobody sees, and that an AI reads or that shows the program as another; or None."""
    return None if src.isascii() else re.search(UNSEEN_TEXT, src)


def veil(data: bytes, values=()) -> bytes:
    """The bytes without the keys in them. values: texts that are keys whatever they look like."""
    text = data.decode("latin-1")
    for v in values:
        text = text.replace(v, "[secret]")
    out = re.sub(UNSEEN, "", re.sub(SHOWN, "[secret]", text, flags=re.A))
    return data if out == text and not values else out.encode("latin-1")
