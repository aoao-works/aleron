def safe(queens, c):
    row = len(queens)
    return all(q != c and abs(q - c) != row - r for r, q in enumerate(queens))


def solve(n, queens):
    if len(queens) == n:
        return 1
    return sum(solve(n, queens + [c]) for c in range(n) if safe(queens, c))


print(f"solutions={solve(8, [])}")
