import csv
import math

import torch
import torch.nn as nn


def load(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for r in reader:
            if r:
                rows.append([float(v) for v in r])
    t = torch.tensor(rows, dtype=torch.float32)
    return t[:, :64], t[:, 64].long()


def to_patches(X):
    # X: [N, 64] row-major 8x8 -> [N, 4, 16] tokens (TL, TR, BL, BR), each patch row-major
    N = X.shape[0]
    img = X.view(N, 2, 4, 2, 4)
    return img.permute(0, 1, 3, 2, 4).reshape(N, 4, 16)


class Attn(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape

        def split(t):
            return t.view(B, T, self.h, self.dh).transpose(1, 2)

        q = split(self.q(x))
        k = split(self.k(x))
        v = split(self.v(x))
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dh), dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(ctx)


class Block(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, 2)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(32), Block(32)])
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        for b in self.blocks:
            h = b(h)
        h = self.ln(h).reshape(h.shape[0], -1)
        return self.head(h)


def main():
    torch.manual_seed(0)
    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    Ttr = to_patches(Xtr)
    Tte = to_patches(Xte)

    patch_check = Ttr[:, 1, :].sum().item()
    print(f"patch_check={patch_check}")

    model = TinyViT()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)

    n = Ttr.shape[0]
    for e in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(Ttr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Tte).argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
