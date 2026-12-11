import csv
import math

import torch
import torch.nn as nn


def load(name):
    with open(name, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    data = [[float(v) for v in r] for r in rows[1:]]
    x = torch.tensor([r[:-1] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[-1]) for r in data], dtype=torch.long)
    return x, y


def to_patches(x):
    # x: [N, 64] row-major 8x8 images -> [N, 4, 16] tokens (TL, TR, BL, BR)
    n = x.shape[0]
    img = x.reshape(n, 2, 4, 2, 4)           # [N, block_row, pix_row, block_col, pix_col]
    img = img.permute(0, 1, 3, 2, 4)         # [N, block_row, block_col, pix_row, pix_col]
    return img.reshape(n, 4, 16)


class Attn(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        b, t, d = x.shape
        q = self.q(x).reshape(b, t, self.heads, self.dh).transpose(1, 2)
        k = self.k(x).reshape(b, t, self.heads, self.dh).transpose(1, 2)
        v = self.v(x).reshape(b, t, self.heads, self.dh).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dh), dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(b, t, d)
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
        self.blocks = nn.Sequential(Block(32), Block(32))
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.ln(self.blocks(self.embed(tokens)))
        return self.head(h.reshape(h.shape[0], -1))


def main():
    xtr, ytr = load("train.csv")
    xte, yte = load("test.csv")

    ptr = to_patches(xtr)
    pte = to_patches(xte)
    patch_check = ptr[:, 1, :].sum().item()
    print(f"patch_check={patch_check}")

    torch.manual_seed(0)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = ptr.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(ptr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(pte).argmax(1)
    test_acc = (pred == yte).float().mean().item()
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
