import json
import re
from collections import Counter


def type_ok(value, t):
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return type(value) is int
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "list":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    return False


def check(value, desc, path, out):
    t = desc["type"]
    if not type_ok(value, t):
        out.append((path, f"expected {t}"))
        return

    if t == "string":
        if "pattern" in desc and not re.fullmatch(desc["pattern"], value):
            out.append((path, f"does not match {desc['pattern']}"))
        if "enum" in desc and value not in desc["enum"]:
            out.append((path, "not one of " + "|".join(desc["enum"])))
    elif t in ("integer", "number"):
        if "min" in desc and value < desc["min"]:
            out.append((path, f"below {desc['min']}"))
        if "max" in desc and value > desc["max"]:
            out.append((path, f"above {desc['max']}"))
    elif t == "list":
        if "maxItems" in desc and len(value) > desc["maxItems"]:
            out.append((path, f"more than {desc['maxItems']} items"))
        if "items" in desc:
            for i, item in enumerate(value):
                check(item, desc["items"], f"{path}[{i}]", out)
    elif t == "object":
        fields = desc.get("fields", {})
        for name, fdesc in fields.items():
            fpath = f"{path}.{name}"
            if name in value:
                check(value[name], fdesc, fpath, out)
            elif not fdesc.get("optional"):
                out.append((fpath, "missing"))
        for name in value:
            if name not in fields:
                out.append((f"{path}.{name}", "unknown field"))


with open("schema.json", encoding="utf-8") as f:
    schema = json.load(f)
with open("records.json", encoding="utf-8") as f:
    records = json.load(f)

total_faults = 0
fine = 0
names = Counter()

for k, record in enumerate(records):
    faults = []
    check(record, schema, "", faults)
    if not faults:
        fine += 1
    for path, text in faults:
        print(f"record {k}{path}: {text}")
        total_faults += 1
        found = re.findall(r"\.([^.\[]+)", path)
        if found:
            names[found[-1]] += 1

print(f"{fine} of {len(records)} records are fine, {total_faults} faults")
for name, count in sorted(names.items(), key=lambda kv: (-kv[1], kv[0]))[:3]:
    print(f"{name} {count}")
