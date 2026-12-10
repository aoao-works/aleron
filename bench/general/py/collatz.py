def steps(n):
    count = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        count += 1
    return count


best, best_n = 0, 1
for n in range(1, 300000):
    s = steps(n)
    if s > best:
        best, best_n = s, n
print(f"longest={best_n} steps={best}")
