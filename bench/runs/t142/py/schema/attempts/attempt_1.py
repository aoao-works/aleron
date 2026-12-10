import json
import re


def check(value, desc, path, faults):
    t = desc["type"]

    def bad(msg):
        faults.append((path, msg))

    if t == "string":
        if not isinstance(value, str):
            bad("expected string")
            return
        if "pattern" in desc and re.fullmatch(desc["pattern"], value) is None:
            bad("does not match " + desc["pattern"])
        if "enum" in desc and value not in desc["enum"]:
            bad("not one of " + "|".join(desc["enum"]))
    elif t in ("integer", "number"):
        if isinstance(value, bool):
            bad("expected " + t)
            return
        if t == "integer" and not isinstance(value, int):
            bad("expected integer")
            return
        if t == "number" and not isinstance(value, (int, float)):
            bad("expected number")
            return
        if "min" in desc and value < desc["min"]:
            bad("below " + str(desc["min"]))
        if "max" in desc and value > desc["max"]:
            bad("above " + str(desc["max"]))
    elif t == "boolean":
        if not isinstance(value, bool):
            bad("expected boolean")
    elif t == "list":
        if not isinstance(value, list):
            bad("expected list")
            return
        if "maxItems" in desc and len(value) > desc["maxItems"]:
            bad("more than %s items" % desc["maxItems"])
        if "items" in desc:
            for i, item in enumerate(value):
                check(item, desc["items"], "%s[%d]" % (path, i), faults)
    elif t == "object":
        if not isinstance(value, dict):
            bad("expected object")
            return
        fields = desc.get("fields", {})
        for name, sub in fields.items():
            if name in value:
                check(value[name], sub, path + "." + name, faults)
            elif not sub.get("optional", False):
                faults.append((path + "." + name, "missing"))
        for key in value:
            if key not in fields:
                faults.append((path + "." + key, "unknown field"))


def main():
    with open("schema.json", encoding="utf-8") as f:
        schema = json.load(f)
    with open("records.json", encoding="utf-8") as f:
        records = json.load(f)

    out = []
    fine = 0
    total = 0
    name_counts = {}
    for k, rec in enumerate(records):
        faults = []
        check(rec, schema, "", faults)
        if not faults:
            fine += 1
        for path, msg in faults:
            out.append("record %d%s: %s" % (k, path, msg))
            total += 1
            names = re.findall(r"\.([^.\[\]]+)", path)
            if names:
                name_counts[names[-1]] = name_counts.get(names[-1], 0) + 1

    out.append("%d of %d records are fine, %d faults" % (fine, len(records), total))
    top = sorted(name_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    for name, n in top:
        out.append("%s %d" % (name, n))
    print("\n".join(out))


main()
