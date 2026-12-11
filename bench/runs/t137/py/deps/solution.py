import heapq


def main():
    with open("deps.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    needs = {}
    for line in lines:
        if not line.strip():
            continue
        left, _, right = line.partition(":")
        name = left.strip()
        needs[name] = set(right.split())

    # Kahn's algorithm, always taking the alphabetically first buildable module.
    remaining = {m: set(d for d in ds if d in needs) for m, ds in needs.items()}
    # modules with a needed module that has no line can never be built
    undefined_need = {m for m, ds in needs.items() if any(d not in needs for d in ds)}

    dependents = {m: [] for m in needs}
    for m, ds in remaining.items():
        for d in ds:
            dependents[d].append(m)

    heap = [m for m, ds in remaining.items() if not ds]
    heapq.heapify(heap)
    order = []
    depth = {}
    built = set()
    waiting = {m: len(ds) for m, ds in remaining.items()}

    while heap:
        m = heapq.heappop(heap)
        if m in undefined_need:
            continue
        order.append(m)
        built.add(m)
        depth[m] = 1 + max((depth[d] for d in needs[m]), default=0)
        for p in dependents[m]:
            waiting[p] -= 1
            if waiting[p] == 0:
                heapq.heappush(heap, p)

    stuck = sorted(m for m in needs if m not in built)
    print("order: %s" % " ".join(order))
    print("stuck: %s" % " ".join(stuck))
    print("depth: %d" % (max(depth.values()) if depth else 0))


main()
