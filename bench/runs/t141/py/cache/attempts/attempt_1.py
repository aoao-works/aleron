def main():
    caches = {}
    out = []
    clock = 0

    def choose_victim(c):
        entries = c["entries"]
        policy = c["policy"]
        if policy == "lru":
            return min(entries, key=lambda k: entries[k]["last"])
        if policy == "fifo":
            return min(entries, key=lambda k: entries[k]["stored"])
        return min(entries, key=lambda k: (entries[k]["uses"], entries[k]["last"]))

    with open("commands.txt", encoding="utf-8") as f:
        lines = f.read().split("\n")

    for raw in lines:
        parts = raw.split()
        if not parts:
            continue
        cmd = parts[0]
        if cmd == "new":
            _, name, policy, cap = parts[:4]
            caches[name] = {
                "policy": policy,
                "cap": int(cap),
                "entries": {},
                "hits": 0,
                "misses": 0,
                "thrown": 0,
            }
            continue

        name = parts[1]
        c = caches.get(name)
        if c is None:
            out.append(f"no cache {name}")
            continue
        entries = c["entries"]
        clock += 1

        if cmd == "put":
            key, value = parts[2], parts[3]
            if key in entries:
                ent = entries[key]
                ent["value"] = value
                ent["last"] = clock
                ent["uses"] += 1
            else:
                if len(entries) >= c["cap"]:
                    victim = choose_victim(c)
                    del entries[victim]
                    c["thrown"] += 1
                entries[key] = {"value": value, "stored": clock, "last": clock, "uses": 1}
        elif cmd == "get":
            key = parts[2]
            if key in entries:
                ent = entries[key]
                ent["last"] = clock
                ent["uses"] += 1
                c["hits"] += 1
                out.append(ent["value"])
            else:
                c["misses"] += 1
                out.append("miss")
        elif cmd == "drop":
            key = parts[2]
            if key in entries:
                del entries[key]
                out.append("dropped")
            else:
                out.append("miss")
        elif cmd == "keys":
            out.append(",".join(sorted(entries)) if entries else "empty")
        elif cmd == "stats":
            gets = c["hits"] + c["misses"]
            rate = 100 * c["hits"] / gets if gets else 0.0
            out.append(
                f"{name} hits {c['hits']} misses {c['misses']} thrown out {c['thrown']} rate {rate:.1f}%"
            )

    print("\n".join(out))


main()
