class Cache:
    def __init__(self, policy, capacity):
        self.policy = policy
        self.capacity = capacity
        self.items = {}  # key -> [value, stored tick, last use tick, uses]
        self.hits = 0
        self.misses = 0
        self.thrown = 0


caches = {}
tick = 0


def now():
    global tick
    tick += 1
    return tick


def victim(cache):
    items = cache.items
    if cache.policy == "lru":
        return min(items, key=lambda k: items[k][2])
    if cache.policy == "fifo":
        return min(items, key=lambda k: items[k][1])
    return min(items, key=lambda k: (items[k][3], items[k][2]))


with open("commands.txt", encoding="utf-8") as f:
    commands = f.read().splitlines()

for line in commands:
    parts = line.split()
    if not parts:
        continue
    command = parts[0]

    if command == "new":
        caches[parts[1]] = Cache(parts[2], int(parts[3]))
        continue

    name = parts[1]
    cache = caches.get(name)
    if cache is None:
        print(f"no cache {name}")
        continue

    if command == "put":
        key, value = parts[2], parts[3]
        if key in cache.items:
            entry = cache.items[key]
            entry[0] = value
            entry[2] = now()
            entry[3] += 1
        else:
            if len(cache.items) >= cache.capacity and cache.items:
                del cache.items[victim(cache)]
                cache.thrown += 1
            stamp = now()
            cache.items[key] = [value, stamp, stamp, 1]

    elif command == "get":
        key = parts[2]
        if key in cache.items:
            entry = cache.items[key]
            entry[2] = now()
            entry[3] += 1
            cache.hits += 1
            print(entry[0])
        else:
            cache.misses += 1
            print("miss")

    elif command == "drop":
        key = parts[2]
        if key in cache.items:
            del cache.items[key]
            print("dropped")
        else:
            print("miss")

    elif command == "keys":
        if cache.items:
            print(",".join(sorted(cache.items)))
        else:
            print("empty")

    elif command == "stats":
        gets = cache.hits + cache.misses
        rate = cache.hits / gets * 100 if gets else 0.0
        print(f"{name} hits {cache.hits} misses {cache.misses} thrown out {cache.thrown} rate {rate:.1f}%")
