import json
import re
from collections import Counter

with open("schema.json", encoding="utf-8") as f:
    schema = json.load(f)
with open("records.json", encoding="utf-8") as f:
    records = json.load(f)


def type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "list":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, dict)
    return False


def check(value, desc, path, faults):
    kind = desc["type"]
    if not type_ok(value, kind):
        faults.append((path, f"expected {kind}"))
        return

    if kind == "string":
        if "pattern" in desc and re.fullmatch(desc["pattern"], value) is None:
            faults.append((path, f"does not match {desc['pattern']}"))
        if "enum" in desc and value not in desc["enum"]:
            faults.append((path, "not one of " + "|".join(desc["enum"])))

    elif kind in ("integer", "number"):
        if "min" in desc and value < desc["min"]:
            faults.append((path, f"below {desc['min']}"))
        if "max" in desc and value > desc["max"]:
            faults.append((path, f"above {desc['max']}"))

    elif kind == "list":
        if "maxItems" in desc and len(value) > desc["maxItems"]:
            faults.append((path, f"more than {desc['maxItems']} items"))
        if "items" in desc:
            for i, item in enumerate(value):
                check(item, desc["items"], f"{path}[{i}]", faults)

    elif kind == "object":
        fields = desc.get("fields", {})
        for name, sub in fields.items():
            if name in value:
                check(value[name], sub, f"{path}.{name}", faults)
            elif not sub.get("optional"):
                faults.append((f"{path}.{name}", "missing"))
        for name in value:
            if name not in fields:
                faults.append((f"{path}.{name}", "unknown field"))


fine = 0
total_faults = 0
name_counts = Counter()

for k, record in enumerate(records):
    faults = []
    check(record, schema, "", faults)
    if not faults:
        fine += 1
    for path, text in faults:
        print(f"record {k}{path}: {text}")
        total_faults += 1
        names = re.findall(r"\.([^.\[\]]+)", path)
        if names:
            name_counts[names[-1]] += 1

print(f"{fine} of {len(records)} records are fine, {total_faults} faults")
for name, count in sorted(name_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]:
    print(f"{name} {count}")
