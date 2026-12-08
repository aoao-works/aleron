import csv
import os

import torch
import torch.nn as nn


def find_data(name):
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.getcwd(), here):
        path = os.path.join(base, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name)


def load(name):
    xs, ys = [], []
    with open(find_data(name), newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:64]])
            ys.append(int(row[64]))
    X = torch.tensor(xs, dtype=torch.float32).reshape(-1, 8, 8)
    y = torch.tensor(ys, dtype=torch.long)
    return X, y


def to_tokens(X):
    # X: [N, 8, 8] -> [N, 4, 16]; tokens TL, TR, BL, BR; each 4x4 patch flattened row-major
    N = X.shape[0]
    p = X.reshape(N, 2, 4, 2, 4).permute(0, 1, 3, 2, 4)  # N, rowblock, colblock, rowin, colin
    return p.reshape(N, 4, 16)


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
        q = self.q(x).reshape(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).reshape(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).reshape(B, T, self.heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        att = torch.softmax(scores, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, self.heads * self.head_dim)
        return self.out(o)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, 2, 16)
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
        self.blocks = nn.Sequential(Block(32), Block(32))
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        h = self.blocks(h)
        h = self.ln(h)
        return self.head(h.reshape(h.shape[0], -1))


def main():
    torch.manual_seed(0)

    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    Ttr = to_tokens(Xtr)
    Tte = to_tokens(Xte)

    patch_check = Ttr[:, 1, :].sum().item()
    print(f"patch_check={patch_check:.6f}")

    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = Ttr.shape[0]
    bs = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            logits = model(Ttr[idx])
            loss = loss_fn(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Tte).argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
