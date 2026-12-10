caches = {}
clock = 0


def tick():
    global clock
    clock += 1
    return clock


def new_cache(name, policy, capacity):
    caches[name] = {
        "policy": policy,
        "cap": int(capacity),
        "entries": {},  # key -> [value, stored_at, last_use, uses]
        "hits": 0,
        "misses": 0,
        "thrown": 0,
    }


def victim(c):
    entries = c["entries"]
    policy = c["policy"]
    if policy == "lru":
        return min(entries, key=lambda k: entries[k][2])
    if policy == "fifo":
        return min(entries, key=lambda k: entries[k][1])
    # lfu: fewest uses, then the one whose last use is longest ago
    return min(entries, key=lambda k: (entries[k][3], entries[k][2]))


def put(c, key, value):
    entries = c["entries"]
    now = tick()
    if key in entries:
        e = entries[key]
        e[0] = value
        e[2] = now
        e[3] += 1
        return
    if c["cap"] <= 0:
        return
    if len(entries) >= c["cap"]:
        del entries[victim(c)]
        c["thrown"] += 1
    entries[key] = [value, now, now, 1]


def get(c, key):
    entries = c["entries"]
    if key in entries:
        e = entries[key]
        e[2] = tick()
        e[3] += 1
        c["hits"] += 1
        return e[0]
    c["misses"] += 1
    return None


def main():
    out = []
    with open("commands.txt", encoding="utf-8") as f:
        lines = [ln.split() for ln in f]
    for parts in lines:
        if not parts:
            continue
        cmd = parts[0]
        if cmd == "new":
            new_cache(parts[1], parts[2], parts[3])
            continue
        name = parts[1]
        if name not in caches:
            out.append(f"no cache {name}")
            continue
        c = caches[name]
        if cmd == "put":
            put(c, parts[2], parts[3])
        elif cmd == "get":
            v = get(c, parts[2])
            out.append("miss" if v is None else v)
        elif cmd == "drop":
            if parts[2] in c["entries"]:
                del c["entries"][parts[2]]
                out.append("dropped")
            else:
                out.append("miss")
        elif cmd == "keys":
            ks = sorted(c["entries"])
            out.append(",".join(ks) if ks else "empty")
        elif cmd == "stats":
            gets = c["hits"] + c["misses"]
            rate = (c["hits"] * 100.0 / gets) if gets else 0.0
            out.append(
                f"{name} hits {c['hits']} misses {c['misses']} thrown out {c['thrown']} rate {rate:.1f}%"
            )
    print("\n".join(out))


main()
