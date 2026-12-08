import csv
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    li = header.index("label") if "label" in header else len(header) - 1
    pix_idx = [i for i, h in enumerate(header) if i != li]
    # order pixels p0..p63 by name if possible
    try:
        pix_idx.sort(key=lambda i: int(header[i].lstrip("pP")))
    except ValueError:
        pass
    X = np.array([[float(r[i]) for i in pix_idx] for r in rows], dtype=np.float64)
    y = np.array([int(float(r[li])) for r in rows], dtype=np.int64)
    return X, y


def patchify(X):
    n = X.shape[0]
    t = X.reshape(n, 2, 4, 2, 4)          # (rowblock, r, colblock, c)
    t = t.transpose(0, 1, 3, 2, 4)        # (rowblock, colblock, r, c)
    return t.reshape(n, 4, 16)


class Block(nn.Module):
    def __init__(self, d=32, heads=2, hd=16, mlp=64):
        super().__init__()
        self.heads, self.hd = heads, hd
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp)
        self.fc2 = nn.Linear(mlp, d)

    def attn(self, x):
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.heads, self.hd).transpose(1, 2)
        k = self.k(x).view(b, t, self.heads, self.hd).transpose(1, 2)
        v = self.v(x).view(b, t, self.heads, self.hd).transpose(1, 2)
        s = q @ k.transpose(-2, -1) / math.sqrt(self.hd)
        a = torch.softmax(s, dim=-1)
        out = (a @ v).transpose(1, 2).reshape(b, t, d)
        return self.o(out)

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        return self.head(h.reshape(h.shape[0], -1))


def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    Ptr = patchify(Xtr)
    Pte = patchify(Xte)
    print(f"patch_check={Ptr[:, 1, :].sum():.4f}")

    scale = float(np.abs(Xtr).max())
    if scale <= 0:
        scale = 1.0
    xtr = torch.tensor(Ptr / scale, dtype=torch.float32)
    xte = torch.tensor(Pte / scale, dtype=torch.float32)
    ttr = torch.tensor(ytr)
    tte = torch.tensor(yte)

    model = ViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    n = xtr.shape[0]
    bs = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            logits = model(xtr[idx])
            loss = F.cross_entropy(logits, ttr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * idx.shape[0]
        model.eval()
        with torch.no_grad():
            tr_acc = (model(xtr).argmax(1) == ttr).float().mean().item()
        print(f"epoch {epoch + 1} loss={total / n:.4f} train_acc={tr_acc:.4f}")

    model.eval()
    with torch.no_grad():
        acc = (model(xte).argmax(1) == tte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
