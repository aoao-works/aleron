import heapq


def main():
    with open('deps.txt', encoding='utf-8') as f:
        text = f.read()

    needs = {}
    for line in text.split('\n'):
        if not line.strip():
            continue
        left, _, right = line.partition(':')
        module = left.strip()
        needs[module] = set(right.split())

    # Modules that depend on each module.
    needed_by = {m: [] for m in needs}
    for module, deps in needs.items():
        for d in deps:
            if d in needed_by:
                needed_by[d].append(module)

    waiting = {m: len(deps) for m, deps in needs.items()}
    ready = [m for m in needs if waiting[m] == 0]
    heapq.heapify(ready)

    order = []
    depth = {}
    while ready:
        module = heapq.heappop(ready)
        order.append(module)
        depth[module] = 1 + max((depth[d] for d in needs[module]), default=0)
        for dependent in needed_by[module]:
            waiting[dependent] -= 1
            if waiting[dependent] == 0:
                heapq.heappush(ready, dependent)

    built = set(order)
    stuck = sorted(m for m in needs if m not in built)
    longest = max(depth.values(), default=0)

    print(f'order: {" ".join(order)}')
    print(f'stuck: {" ".join(stuck)}')
    print(f'depth: {longest}')


main()
