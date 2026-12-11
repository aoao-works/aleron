import heapq


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def main():
    deps = {}
    for raw in read_lines("deps.txt"):
        if ":" not in raw:
            continue
        left, right = raw.split(":", 1)
        deps[left.strip()] = set(right.split())

    need = {m: len(d) for m, d in deps.items()}
    dependents = {}
    for m, ds in deps.items():
        for d in ds:
            dependents.setdefault(d, []).append(m)

    heap = [m for m in deps if need[m] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        m = heapq.heappop(heap)
        order.append(m)
        for x in dependents.get(m, []):
            need[x] -= 1
            if need[x] == 0:
                heapq.heappush(heap, x)

    built = set(order)
    stuck = sorted(m for m in deps if m not in built)

    depth = {}
    for m in order:
        depth[m] = 1 + max((depth[d] for d in deps[m]), default=0)
    longest = max(depth.values(), default=0)

    print(f"order: {' '.join(order)}")
    print(f"stuck: {' '.join(stuck)}")
    print(f"depth: {longest}")


main()
