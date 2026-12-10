caches = {}
clock = 0
out = []


def choose_victim(cache):
    items = cache["items"]
    kind = cache["kind"]
    if kind == "lru":
        return min(items, key=lambda k: items[k]["last"])
    if kind == "fifo":
        return min(items, key=lambda k: items[k]["stored"])
    return min(items, key=lambda k: (items[k]["uses"], items[k]["last"]))


with open("commands.txt", encoding="utf-8") as f:
    lines = f.read().splitlines()

for line in lines:
    parts = line.split()
    if not parts:
        continue
    cmd = parts[0]
    if cmd == "new":
        caches[parts[1]] = {
            "kind": parts[2],
            "cap": int(parts[3]),
            "items": {},
            "hits": 0,
            "misses": 0,
            "thrown": 0,
        }
        continue

    name = parts[1]
    cache = caches.get(name)
    if cache is None:
        out.append(f"no cache {name}")
        continue
    items = cache["items"]
    clock += 1

    if cmd == "put":
        key, value = parts[2], parts[3]
        if key in items:
            entry = items[key]
            entry["value"] = value
            entry["uses"] += 1
            entry["last"] = clock
        else:
            if cache["cap"] > 0 and len(items) >= cache["cap"]:
                victim = choose_victim(cache)
                del items[victim]
                cache["thrown"] += 1
            if cache["cap"] > 0:
                items[key] = {"value": value, "stored": clock, "last": clock, "uses": 1}

    elif cmd == "get":
        key = parts[2]
        if key in items:
            cache["hits"] += 1
            entry = items[key]
            entry["uses"] += 1
            entry["last"] = clock
            out.append(entry["value"])
        else:
            cache["misses"] += 1
            out.append("miss")

    elif cmd == "drop":
        key = parts[2]
        if key in items:
            del items[key]
            out.append("dropped")
        else:
            out.append("miss")

    elif cmd == "keys":
        out.append(",".join(sorted(items)) if items else "empty")

    elif cmd == "stats":
        gets = cache["hits"] + cache["misses"]
        rate = cache["hits"] / gets * 100 if gets else 0.0
        out.append(
            f"{name} hits {cache['hits']} misses {cache['misses']} "
            f"thrown out {cache['thrown']} rate {rate:.1f}%"
        )

print("\n".join(out))
