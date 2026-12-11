import heapq
from collections import defaultdict


def main():
    needs = {}
    with open("deps.txt", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or ":" not in line:
                continue
            left, right = line.split(":", 1)
            mod = left.strip()
            deps = set(right.split())
            needs.setdefault(mod, set()).update(deps)
            for d in deps:
                needs.setdefault(d, set())

    dependents = defaultdict(set)
    remaining = {}
    for m, ds in needs.items():
        remaining[m] = len(ds)
        for d in ds:
            dependents[d].add(m)

    heap = [m for m, c in remaining.items() if c == 0]
    heapq.heapify(heap)

    order = []
    depth = {}
    built = set()
    while heap:
        m = heapq.heappop(heap)
        order.append(m)
        built.add(m)
        depth[m] = 1 + max((depth[d] for d in needs[m]), default=0)
        for p in dependents[m]:
            remaining[p] -= 1
            if remaining[p] == 0:
                heapq.heappush(heap, p)

    stuck = sorted(m for m in needs if m not in built)
    longest = max(depth.values(), default=0)

    print("order: " + " ".join(order))
    print("stuck: " + " ".join(stuck))
    print("depth: " + str(longest))


if __name__ == "__main__":
    main()
