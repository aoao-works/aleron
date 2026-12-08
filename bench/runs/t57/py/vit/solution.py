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
    data = np.array([[float(v) for v in r[:64]] for r in rows], dtype=np.float32)
    labels = np.array([int(float(r[64])) for r in rows], dtype=np.int64)
    return data, labels


def to_tokens(images):
    # images: [N, 64] row-major 8x8 -> [N, 8, 8]
    imgs = images.reshape(-1, 8, 8)
    tl = imgs[:, 0:4, 0:4]
    tr = imgs[:, 0:4, 4:8]
    bl = imgs[:, 4:8, 0:4]
    br = imgs[:, 4:8, 4:8]
    patches = np.stack([tl, tr, bl, br], axis=1)  # [N, 4, 4, 4]
    return patches.reshape(-1, 4, 16).astype(np.float32)


class Attention(nn.Module):
    def __init__(self, dim=32, heads=2):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        ctx = (weights @ v).transpose(1, 2).reshape(b, t, d)
        return self.out(ctx)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads=2)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, dim),
        )

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.Sequential(Block(32), Block(32))
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        h = self.blocks(h)
        h = self.norm(h)
        h = h.reshape(h.shape[0], -1)  # flatten 4 tokens in order -> 128
        return self.head(h)


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    train_tokens = to_tokens(train_x)
    test_tokens = to_tokens(test_x)

    patch_check = float(train_tokens[:, 1, :].sum())
    print(f"patch_check={patch_check:.6f}")

    Xtr = torch.from_numpy(train_tokens)
    Ytr = torch.from_numpy(train_y)
    Xte = torch.from_numpy(test_tokens)
    Yte = torch.from_numpy(test_y)

    model = TinyViT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    batch_size = 50
    n = Xtr.shape[0]

    model.train()
    for epoch in range(20):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            logits = model(Xtr[idx])
            loss = F.cross_entropy(logits, Ytr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(Xte).argmax(dim=1)
    acc = float((preds == Yte).float().mean())
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
