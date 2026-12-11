class Cache:
    def __init__(self, policy, capacity):
        self.policy = policy
        self.capacity = int(capacity)
        self.values = {}  # key -> value
        self.stored = {}  # key -> counter when stored
        self.last = {}  # key -> counter of the last use
        self.uses = {}  # key -> number of uses
        self.hits = 0
        self.misses = 0
        self.thrown = 0
        self.clock = 0

    def tick(self):
        self.clock += 1
        return self.clock

    def remove(self, key):
        del self.values[key]
        del self.stored[key]
        del self.last[key]
        del self.uses[key]

    def use(self, key):
        self.last[key] = self.tick()
        self.uses[key] += 1

    def victim(self):
        if self.policy == "lru":
            return min(self.values, key=lambda k: self.last[k])
        if self.policy == "fifo":
            return min(self.values, key=lambda k: self.stored[k])
        return min(self.values, key=lambda k: (self.uses[k], self.last[k]))

    def put(self, key, value):
        if key in self.values:
            self.values[key] = value
            self.use(key)
            return
        if self.values and len(self.values) >= self.capacity:
            self.remove(self.victim())
            self.thrown += 1
        self.values[key] = value
        self.stored[key] = self.tick()
        self.last[key] = self.clock
        self.uses[key] = 1

    def get(self, key):
        if key in self.values:
            self.hits += 1
            self.use(key)
            return self.values[key]
        self.misses += 1
        return None

    def drop(self, key):
        if key not in self.values:
            return False
        self.remove(key)
        return True


caches = {}

with open("commands.txt", encoding="utf-8") as f:
    lines = f.read().splitlines()

for line in lines:
    parts = line.split()
    if not parts:
        continue
    command = parts[0]
    if command == "new":
        caches[parts[1]] = Cache(parts[2], parts[3])
        continue

    name = parts[1]
    if name not in caches:
        print(f"no cache {name}")
        continue
    cache = caches[name]

    if command == "put":
        cache.put(parts[2], parts[3])
    elif command == "get":
        value = cache.get(parts[2])
        print("miss" if value is None else value)
    elif command == "drop":
        print("dropped" if cache.drop(parts[2]) else "miss")
    elif command == "keys":
        keys = sorted(cache.values)
        print(",".join(keys) if keys else "empty")
    elif command == "stats":
        total = cache.hits + cache.misses
        rate = cache.hits * 100 / total if total else 0.0
        print(f"{name} hits {cache.hits} misses {cache.misses} thrown out {cache.thrown} rate {rate:.1f}%")
