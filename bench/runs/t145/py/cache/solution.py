caches = {}
clock = 0


def tick():
    global clock
    clock += 1
    return clock


class Cache:
    def __init__(self, kind, capacity):
        self.kind = kind
        self.capacity = int(capacity)
        self.entries = {}  # key -> dict(value, stored, last, uses)
        self.hits = 0
        self.misses = 0
        self.thrown = 0

    def victim(self):
        if self.kind == "lru":
            return min(self.entries, key=lambda k: self.entries[k]["last"])
        if self.kind == "fifo":
            return min(self.entries, key=lambda k: self.entries[k]["stored"])
        return min(self.entries, key=lambda k: (self.entries[k]["uses"],
                                                self.entries[k]["last"]))


def run(line):
    parts = line.split()
    if not parts:
        return None
    cmd = parts[0]
    if cmd == "new":
        _, name, kind, capacity = parts
        caches[name] = Cache(kind, capacity)
        return None

    name = parts[1]
    cache = caches.get(name)
    if cache is None:
        return f"no cache {name}"

    if cmd == "put":
        key, value = parts[2], parts[3]
        now = tick()
        if key in cache.entries:
            entry = cache.entries[key]
            entry["value"] = value
            entry["last"] = now
            entry["uses"] += 1
            return None
        if len(cache.entries) >= cache.capacity and cache.entries:
            gone = cache.victim()
            del cache.entries[gone]
            cache.thrown += 1
        cache.entries[key] = {"value": value, "stored": now, "last": now, "uses": 1}
        return None

    if cmd == "get":
        key = parts[2]
        entry = cache.entries.get(key)
        if entry is None:
            cache.misses += 1
            return "miss"
        cache.hits += 1
        entry["last"] = tick()
        entry["uses"] += 1
        return entry["value"]

    if cmd == "drop":
        key = parts[2]
        if key in cache.entries:
            del cache.entries[key]
            return "dropped"
        return "miss"

    if cmd == "keys":
        if not cache.entries:
            return "empty"
        return ",".join(sorted(cache.entries))

    if cmd == "stats":
        gets = cache.hits + cache.misses
        rate = cache.hits * 100 / gets if gets else 0.0
        return (f"{name} hits {cache.hits} misses {cache.misses} "
                f"thrown out {cache.thrown} rate {rate:.1f}%")
    return None


with open("commands.txt", encoding="utf-8") as f:
    for raw in f.read().splitlines():
        result = run(raw)
        if result is not None:
            print(result)
