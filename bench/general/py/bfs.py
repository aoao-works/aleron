from collections import deque


def wall(x, y):
    return (x * 31 + y * 17) % 7 < 2


def shortest(n):
    dist = {(0, 0): 0}
    queue = deque([(0, 0)])
    while queue:
        x, y = queue.popleft()
        if (x, y) == (n - 1, n - 1):
            return dist[(x, y)]
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < n and 0 <= ny < n and not wall(nx, ny) and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(x, y)] + 1
                queue.append((nx, ny))
    return None


d = shortest(400)
print(f"distance={d}" if d is not None else "no path")
