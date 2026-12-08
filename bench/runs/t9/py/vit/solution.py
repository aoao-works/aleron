import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    x = data[:, :64]
    y = data[:, 64].astype(np.int64)
    return x, y


def to_patches(x):
    n = x.shape[0]
    # [N, 8, 8] -> [N, 2(row blk), 4, 2(col blk), 4] -> [N, rb, cb, 4, 4]
    p = x.reshape(n, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4).reshape(n, 4, 16)
    return p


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
        a = F.softmax(s, dim=-1)
        out = (a @ v).transpose(1, 2).reshape(b, t, d)
        return self.o(out)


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
    ptr = to_patches(xtr)
    pte = to_patches(xte)
    print("patch_check=%.4f" % float(ptr[:, 1, :].sum()))

    Xtr = torch.tensor(ptr, dtype=torch.float32)
    Ytr = torch.tensor(ytr, dtype=torch.long)
    Xte = torch.tensor(pte, dtype=torch.float32)
    Yte = torch.tensor(yte, dtype=torch.long)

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
            total += loss.item() * len(idx)
        print("epoch %d loss=%.4f" % (epoch + 1, total / n))

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(dim=1)
        acc = (pred == Yte).float().mean().item()
    print("test_acc=%.4f" % acc)


if __name__ == "__main__":
    main()
