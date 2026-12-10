import csv
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if r]
    data = np.array([[float(v) for v in r] for r in rows], dtype=np.float64)
    X = data[:, :64].reshape(-1, 8, 8)
    y = data[:, 64].astype(np.int64)
    return X, y


def to_patches(X):
    # [N, 8, 8] -> [N, 4, 16]; patch order TL, TR, BL, BR; row-major within each patch
    n = X.shape[0]
    parts = []
    for pi in range(2):
        for pj in range(2):
            parts.append(X[:, pi * 4:(pi + 1) * 4, pj * 4:(pj + 1) * 4].reshape(n, 16))
    return np.stack(parts, axis=1)


class Attention(nn.Module):
    def __init__(self, dim=32, heads=2, head_dim=16):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, _ = x.shape

        def split(t):
            return t.view(B, T, self.heads, self.head_dim).transpose(1, 2)  # B, H, T, D

        q = split(self.q(x))
        k = split(self.k(x))
        v = split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        o = attn @ v  # B, H, T, D
        o = o.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        return self.out(o)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.Sequential(Block(), Block())
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.blocks(self.embed(x))  # B, 4, 32
        h = self.norm(h)
        return self.head(h.reshape(h.shape[0], -1))


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")
    Ptr = to_patches(Xtr)
    Pte = to_patches(Xte)

    patch_check = Ptr[:, 1, :].sum()
    print(f"patch_check={patch_check:.6f}")

    Xt = torch.tensor(Ptr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    Xv = torch.tensor(Pte, dtype=torch.float32)
    yv = torch.tensor(yte, dtype=torch.long)

    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    n = Xt.shape[0]

    for _ in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xv).argmax(dim=1)
    acc = (pred == yv).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
