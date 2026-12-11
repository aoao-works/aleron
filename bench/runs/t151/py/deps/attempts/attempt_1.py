import heapq


def main():
    with open('deps.txt', encoding='utf-8') as f:
        lines = f.read().splitlines()

    needs = {}
    for line in lines:
        if ':' not in line:
            continue
        left, right = line.split(':', 1)
        module = left.strip()
        if not module:
            continue
        needs[module] = set(right.split())

    unmet = {module: len(deps) for module, deps in needs.items()}
    dependents = {module: [] for module in needs}
    for module, deps in needs.items():
        for dep in deps:
            if dep in dependents:
                dependents[dep].append(module)

    ready = [module for module in needs if unmet[module] == 0]
    heapq.heapify(ready)

    order = []
    depth = {}
    while ready:
        module = heapq.heappop(ready)
        order.append(module)
        depth[module] = 1 + max((depth[dep] for dep in needs[module]), default=0)
        for dependent in dependents[module]:
            unmet[dependent] -= 1
            if unmet[dependent] == 0:
                heapq.heappush(ready, dependent)

    stuck = sorted(module for module in needs if module not in depth)
    longest = max(depth.values(), default=0)

    print('order: ' + ' '.join(order))
    print('stuck: ' + ' '.join(stuck))
    print(f'depth: {longest}')


main()
