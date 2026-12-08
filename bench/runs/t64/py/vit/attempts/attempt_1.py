import csv
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


def find_file(name):
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.getcwd(), here):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return name


def load_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if r]
    X = torch.tensor([[float(v) for v in r[:64]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[64])) for r in rows], dtype=torch.long)
    return X, y


def to_patches(X):
    # X: [N, 64] row-major 8x8 -> [N, 4, 16]; order TL, TR, BL, BR; each patch row-major
    img = X.view(-1, 8, 8)
    patches = [
        img[:, 0:4, 0:4],
        img[:, 0:4, 4:8],
        img[:, 4:8, 0:4],
        img[:, 4:8, 4:8],
    ]
    flat = [p.reshape(-1, 16) for p in patches]
    return torch.stack(flat, dim=1)


class Attention(nn.Module):
    def __init__(self, dim=32, heads=2):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads  # 16
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, D = x.shape
        H, hd = self.heads, self.head_dim
        q = self.q(x).view(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]
        k = self.k(x).view(B, T, H, hd).transpose(1, 2)
        v = self.v(x).view(B, T, H, hd).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)  # [B, H, T, T]
        att = F.softmax(scores, dim=-1)
        o = att @ v  # [B, H, T, hd]
        o = o.transpose(1, 2).reshape(B, T, D)
        return self.out(o)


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
    def __init__(self, dim=32, num_tokens=4, num_classes=4):
        super().__init__()
        self.embed = nn.Linear(16, dim)
        self.blocks = nn.Sequential(Block(dim), Block(dim))
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(num_tokens * dim, num_classes)

    def forward(self, tokens):
        h = self.embed(tokens)  # [B, 4, 32]
        h = self.blocks(h)
        h = self.ln(h)
        h = h.reshape(h.shape[0], -1)  # [B, 128]
        return self.head(h)


def main():
    random.seed(0)
    torch.manual_seed(0)

    X_train, y_train = load_csv(find_file("train.csv"))
    X_test, y_test = load_csv(find_file("test.csv"))

    tok_train = to_patches(X_train)  # [600, 4, 16]
    tok_test = to_patches(X_test)    # [200, 4, 16]

    patch_sum = tok_train[:, 1, :].sum().item()
    print(f"patch_check={patch_sum:.6f}")

    model = TinyViT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()

    n = tok_train.shape[0]
    batch_size = 50
    epochs = 20

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = tok_train[idx]
            yb = y_train[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(tok_test)
        pred = logits.argmax(dim=1)
        acc = (pred == y_test).float().mean().item()

    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
