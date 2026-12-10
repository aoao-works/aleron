import json
import re

records = json.load(open("records.json", encoding="utf-8"))
schema = json.load(open("schema.json", encoding="utf-8"))
faults = []


def fits(v, t):
    if t in ("integer", "number"):
        return isinstance(v, int) and not isinstance(v, bool) or t == "number" and isinstance(v, float)
    return isinstance(v, {"string": str, "boolean": bool, "list": list, "object": dict}[t])


def check(v, d, path):
    t = d["type"]
    if not fits(v, t):
        faults.append((path, f"expected {t}"))
        return
    if t == "string":
        if "pattern" in d and not re.fullmatch(d["pattern"], v):
            faults.append((path, f"does not match {d['pattern']}"))
        if "enum" in d and v not in d["enum"]:
            faults.append((path, "not one of " + "|".join(d["enum"])))
    elif t in ("integer", "number"):
        if "min" in d and v < d["min"]:
            faults.append((path, f"below {d['min']}"))
        if "max" in d and v > d["max"]:
            faults.append((path, f"above {d['max']}"))
    elif t == "list":
        if "maxItems" in d and len(v) > d["maxItems"]:
            faults.append((path, f"more than {d['maxItems']} items"))
        if "items" in d:
            for i, x in enumerate(v):
                check(x, d["items"], f"{path}[{i}]")
    elif t == "object":
        for k, f in d["fields"].items():
            if k in v:
                check(v[k], f, f"{path}.{k}")
            elif not f.get("optional"):
                faults.append((f"{path}.{k}", "missing"))
        for k in v:
            if k not in d["fields"]:
                faults.append((f"{path}.{k}", "unknown field"))


fine, total, names = 0, 0, {}
for k, r in enumerate(records):
    faults.clear()
    check(r, schema, "")
    fine += not faults
    total += len(faults)
    for p, f in faults:
        print(f"record {k}{p}: {f}")
        m = re.findall(r"\.([^.\[]+)", p)
        if m:
            names[m[-1]] = names.get(m[-1], 0) + 1
print(f"{fine} of {len(records)} records are fine, {total} faults")
for n in sorted(names, key=lambda n: (-names[n], n))[:3]:
    print(n, names[n])
