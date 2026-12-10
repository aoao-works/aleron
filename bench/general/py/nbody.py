import math


class Body:
    def __init__(self, x, y, vx, vy, mass):
        self.x, self.y, self.vx, self.vy, self.mass = x, y, vx, vy, mass


def step(bodies, dt):
    for b in bodies:
        ax = ay = 0.0
        for o in bodies:
            dx, dy = o.x - b.x, o.y - b.y
            d2 = dx * dx + dy * dy + 0.01
            f = o.mass / (d2 * math.sqrt(d2))
            ax += dx * f
            ay += dy * f
        b.vx += ax * dt
        b.vy += ay * dt
    for b in bodies:
        b.x += b.vx * dt
        b.y += b.vy * dt


bodies = [Body(float(i % 4), float(i // 4), 0.0, 0.0, 1.0 + i * 0.1) for i in range(12)]
for _ in range(3000):
    step(bodies, 0.001)
energy = sum(0.5 * b.mass * (b.vx ** 2 + b.vy ** 2) for b in bodies)
print(f"energy={energy:.6f}")
