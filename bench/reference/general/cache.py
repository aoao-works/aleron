caches, clock = {}, 0
for line in open("commands.txt", encoding="utf-8"):
    clock += 1
    cmd, name, *rest = line.split()
    if cmd == "new":
        caches[name] = {"kind": rest[0], "cap": int(rest[1]), "d": {}, "hits": 0, "misses": 0, "out": 0}
        continue
    if name not in caches:
        print(f"no cache {name}")
        continue
    c = caches[name]
    d = c["d"]                      # key -> [value, stored, last use, uses]
    if cmd == "put":
        k, v = rest
        if k in d:
            d[k][0], d[k][2] = v, clock
            d[k][3] += 1
            continue
        if len(d) >= c["cap"]:
            rank = {"lru": lambda x: d[x][2], "fifo": lambda x: d[x][1], "lfu": lambda x: (d[x][3], d[x][2])}[c["kind"]]
            del d[min(d, key=rank)]
            c["out"] += 1
        d[k] = [v, clock, clock, 1]
    elif cmd == "get":
        e = d.get(rest[0])
        if e is None:
            c["misses"] += 1
            print("miss")
        else:
            c["hits"] += 1
            e[2] = clock
            e[3] += 1
            print(e[0])
    elif cmd == "drop":
        print("dropped" if d.pop(rest[0], None) else "miss")
    elif cmd == "keys":
        print(",".join(sorted(d)) or "empty")
    else:
        g = c["hits"] + c["misses"]
        print(f"{name} hits {c['hits']} misses {c['misses']} thrown out {c['out']} rate {100 * c['hits'] / g if g else 0:.1f}%")
