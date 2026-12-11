import heapq


def main():
    with open("deps.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    needs = {}
    for line in lines:
        if not line.strip():
            continue
        left, _sep, right = line.partition(":")
        needs[left.strip()] = set(right.split())

    dependents = {module: [] for module in needs}
    remaining = {}
    for module, deps in needs.items():
        remaining[module] = len(deps)
        for dep in deps:
            if dep in dependents:
                dependents[dep].append(module)

    heap = [module for module in needs if remaining[module] == 0]
    heapq.heapify(heap)

    order = []
    depth = {}
    built = set()
    while heap:
        module = heapq.heappop(heap)
        order.append(module)
        built.add(module)
        depth[module] = 1 + max((depth[d] for d in needs[module]), default=0)
        for dependent in dependents[module]:
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                heapq.heappush(heap, dependent)

    stuck = sorted(module for module in needs if module not in built)
    longest = max(depth.values(), default=0)

    print(f"order: {' '.join(order)}".rstrip())
    print(f"stuck: {' '.join(stuck)}".rstrip())
    print(f"depth: {longest}")


main()
