def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            if a[i] == b[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i][j + 1], dp[i + 1][j])
    return dp[len(a)][len(b)]


def make(n, seed):
    s, x = "", seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        s += "abcd"[x // 65536 % 4]
    return s


print(f"lcs={lcs(make(1500, 1), make(1500, 2))}")
