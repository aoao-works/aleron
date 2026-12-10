import json
import re
from collections import Counter


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check(value, desc, path, faults):
    kind = desc["type"]

    if kind == "string":
        if not isinstance(value, str):
            faults.append((path, "expected string"))
            return
        if "pattern" in desc and re.fullmatch(desc["pattern"], value) is None:
            faults.append((path, f"does not match {desc['pattern']}"))
        if "enum" in desc and value not in desc["enum"]:
            faults.append((path, "not one of " + "|".join(desc["enum"])))

    elif kind in ("integer", "number"):
        if kind == "integer":
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = is_number(value)
        if not ok:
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
            for i, item in enumerate(value):
                check(item, desc["items"], f"{path}[{i}]", faults)

    elif kind == "object":
        if not isinstance(value, dict):
            faults.append((path, "expected object"))
            return
        fields = desc.get("fields", {})
        for name, sub in fields.items():
            sub_path = f"{path}.{name}"
            if name in value:
                check(value[name], sub, sub_path, faults)
            elif not sub.get("optional"):
                faults.append((sub_path, "missing"))
        for name in value:
            if name not in fields:
                faults.append((f"{path}.{name}", "unknown field"))


with open("schema.json", encoding="utf-8") as f:
    schema = json.load(f)
with open("records.json", encoding="utf-8") as f:
    records = json.load(f)

out = []
total_faults = 0
fine = 0
name_counts = Counter()

for k, record in enumerate(records):
    faults = []
    check(record, schema, "", faults)
    if not faults:
        fine += 1
    for path, fault in faults:
        out.append(f"record {k}{path}: {fault}")
        total_faults += 1
        names = re.findall(r"\.([^.\[]+)", path)
        if names:
            name_counts[names[-1]] += 1

out.append(f"{fine} of {len(records)} records are fine, {total_faults} faults")
for name, count in sorted(name_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]:
    out.append(f"{name} {count}")

print("\n".join(out))
