import json
import re
from collections import Counter

with open("schema.json", encoding="utf-8") as f:
    schema = json.load(f)
with open("records.json", encoding="utf-8") as f:
    records = json.load(f)


def is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check(value, desc, path, faults):
    kind = desc["type"]

    if kind == "string":
        if not isinstance(value, str):
            faults.append((path, "expected string"))
            return
        if "pattern" in desc and not re.fullmatch(desc["pattern"], value):
            faults.append((path, f"does not match {desc['pattern']}"))
        if "enum" in desc and value not in desc["enum"]:
            faults.append((path, "not one of " + "|".join(desc["enum"])))

    elif kind in ("integer", "number"):
        valid = is_integer(value) if kind == "integer" else is_number(value)
        if not valid:
            faults.append((path, f"expected {kind}"))
            return
        if "min" in desc and value < desc["min"]:
            faults.append((path, f"below {desc['min']}"))
        if "max" in desc and value > desc["max"]:
            faults.append((path, f"above {desc['max']}"))

    elif kind == "boolean":
        if not isinstance(value, bool):
            faults.append((path, "expected boolean"))

    elif kind == "list":
        if not isinstance(value, list):
            faults.append((path, "expected list"))
            return
        if "maxItems" in desc and len(value) > desc["maxItems"]:
            faults.append((path, f"more than {desc['maxItems']} items"))
        if "items" in desc:
            for index, item in enumerate(value):
                check(item, desc["items"], f"{path}[{index}]", faults)

    elif kind == "object":
        if not isinstance(value, dict):
            faults.append((path, "expected object"))
            return
        fields = desc.get("fields", {})
        for name, sub in fields.items():
            if name in value:
                check(value[name], sub, f"{path}.{name}", faults)
            elif not sub.get("optional", False):
                faults.append((f"{path}.{name}", "missing"))
        for key in value:
            if key not in fields:
                faults.append((f"{path}.{key}", "unknown field"))


fine = 0
total_faults = 0
by_name = Counter()

for k, record in enumerate(records):
    faults = []
    check(record, schema, "", faults)
    if not faults:
        fine += 1
    for path, message in faults:
        print(f"record {k}{path}: {message}")
        total_faults += 1
        names = re.findall(r"\.([^.\[\]]+)", path)
        if names:
            by_name[names[-1]] += 1

print(f"{fine} of {len(records)} records are fine, {total_faults} faults")
for name, count in sorted(by_name.items(), key=lambda kv: (-kv[1], kv[0]))[:3]:
    print(f"{name} {count}")
