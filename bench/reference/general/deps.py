needs = {}
for line in open("deps.txt", encoding="utf-8").read().splitlines():
    m, rest = line.split(":")
    needs[m] = rest.split()
order, depth = [], {}
while True:
    ready = sorted(m for m in needs if m not in depth and all(d in depth for d in needs[m]))
    if not ready:
        break
    m = ready[0]
    order.append(m)
    depth[m] = 1 + max([depth[d] for d in needs[m]], default=0)
print("order:", *order)
print("stuck:", *sorted(m for m in needs if m not in depth))
print("depth:", max(depth.values(), default=0))
