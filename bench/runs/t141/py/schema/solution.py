import json
import re
from collections import Counter


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check(v, d, path, faults):
    t = d["type"]
    if t == "string":
        if not isinstance(v, str):
            faults.append((path, "expected string"))
            return
        if "pattern" in d and not re.fullmatch(d["pattern"], v):
            faults.append((path, f"does not match {d['pattern']}"))
        if "enum" in d and v not in d["enum"]:
            faults.append((path, "not one of " + "|".join(d["enum"])))
    elif t in ("integer", "number"):
        ok = is_int(v) if t == "integer" else is_num(v)
        if not ok:
            faults.append((path, f"expected {t}"))
            return
        if "min" in d and v < d["min"]:
            faults.append((path, f"below {d['min']}"))
        if "max" in d and v > d["max"]:
            faults.append((path, f"above {d['max']}"))
    elif t == "boolean":
        if not isinstance(v, bool):
            faults.append((path, "expected boolean"))
    elif t == "list":
        if not isinstance(v, list):
            faults.append((path, "expected list"))
            return
        if "maxItems" in d and len(v) > d["maxItems"]:
            faults.append((path, f"more than {d['maxItems']} items"))
        if "items" in d:
            for i, item in enumerate(v):
                check(item, d["items"], f"{path}[{i}]", faults)
    elif t == "object":
        if not isinstance(v, dict):
            faults.append((path, "expected object"))
            return
        fields = d.get("fields", {})
        for name, sub in fields.items():
            p = f"{path}.{name}"
            if name in v:
                check(v[name], sub, p, faults)
            elif not sub.get("optional"):
                faults.append((p, "missing"))
        for key in v:
            if key not in fields:
                faults.append((f"{path}.{key}", "unknown field"))


def main():
    with open("records.json", encoding="utf-8") as f:
        records = json.load(f)
    with open("schema.json", encoding="utf-8") as f:
        schema = json.load(f)

    out = []
    all_faults = []
    fine = 0
    for k, rec in enumerate(records):
        faults = []
        check(rec, schema, "", faults)
        if not faults:
            fine += 1
        for path, msg in faults:
            out.append(f"record {k}{path}: {msg}")
            all_faults.append(path)

    out.append(f"{fine} of {len(records)} records are fine, {len(all_faults)} faults")

    names = Counter()
    for path in all_faults:
        found = re.findall(r"\.([^.\[\]]+)", path)
        if found:
            names[found[-1]] += 1
    top = sorted(names, key=lambda nm: (-names[nm], nm))[:3]
    for nm in top:
        out.append(f"{nm} {names[nm]}")

    print("\n".join(out))


main()
