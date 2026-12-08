import csv
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        rows = [row for row in r if row]
    data = np.array([[float(v) for v in row[:64]] for row in rows], dtype=np.float32)
    labels = np.array([int(float(row[64])) for row in rows], dtype=np.int64)
    return data, labels


def patchify(x):
    # x: [N, 64] -> [N, 4, 16]; patches TL, TR, BL, BR, each flattened row-major
    n = x.shape[0]
    img = x.reshape(n, 8, 8)
    p = img.reshape(n, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4)  # [N, pr, pc, 4, 4]
    return p.reshape(n, 4, 16)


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
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(b, t, self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(b, t, self.h, self.dh).transpose(1, 2)
        s = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        a = torch.softmax(s, dim=-1)
        y = (a @ v).transpose(1, 2).reshape(b, t, d)
        return self.o(y)


class Block(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, 2)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 64)
        self.fc2 = nn.Linear(64, d)

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(32), Block(32)])
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        return self.head(h.reshape(h.shape[0], -1))


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    xtr, ytr = load("train.csv")
    xte, yte = load("test.csv")
    ptr = patchify(xtr)
    pte = patchify(xte)
    print(f"patch_check={float(ptr[:, 1, :].astype(np.float64).sum()):.4f}")

    Xtr = torch.from_numpy(np.ascontiguousarray(ptr))
    Ytr = torch.from_numpy(ytr)
    Xte = torch.from_numpy(np.ascontiguousarray(pte))
    Yte = torch.from_numpy(yte)

    model = ViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    n = Xtr.shape[0]
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            logits = model(Xtr[idx])
            loss = F.cross_entropy(logits, Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * idx.shape[0]
        print(f"epoch {epoch + 1} loss={total / n:.4f}")

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(dim=1)
        acc = (pred == Yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
