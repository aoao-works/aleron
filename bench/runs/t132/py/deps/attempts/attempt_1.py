import heapq


def main():
    with open("deps.txt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    needs = {}
    for line in lines:
        if ":" not in line:
            continue
        left, right = line.split(":", 1)
        needs[left.strip()] = set(right.split())

    remaining = {m: len(ds) for m, ds in needs.items()}
    dependents = {}
    for m, ds in needs.items():
        for d in ds:
            dependents.setdefault(d, []).append(m)

    heap = [m for m in needs if remaining[m] == 0]
    heapq.heapify(heap)

    depth = {}
    order = []
    while heap:
        m = heapq.heappop(heap)
        order.append(m)
        depth[m] = 1 + max((depth[d] for d in needs[m]), default=0)
        for p in dependents.get(m, []):
            remaining[p] -= 1
            if remaining[p] == 0:
                heapq.heappush(heap, p)

    stuck = sorted(m for m in needs if m not in depth)
    longest = max(depth.values(), default=0)

    print(f"order: {' '.join(order)}".rstrip())
    print(f"stuck: {' '.join(stuck)}".rstrip())
    print(f"depth: {longest}")


main()
