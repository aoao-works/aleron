def matmul(a, b):
    n, m, p = len(a), len(b), len(b[0])
    out = [[0.0] * p for _ in range(n)]
    for i in range(n):
        for j in range(p):
            total = 0.0
            for k in range(m):
                total += a[i][k] * b[k][j]
            out[i][j] = total
    return out


n = 160
a = [[float((i * j) % 7) for j in range(n)] for i in range(n)]
b = [[float((i + j) % 5) for j in range(n)] for i in range(n)]
c = matmul(a, b)
print(f"trace={sum(c[i][i] for i in range(n)):.1f}")
