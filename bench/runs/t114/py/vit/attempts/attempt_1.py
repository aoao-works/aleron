import csv

import torch
import torch.nn as nn


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f)][1:]
    rows = [r for r in rows if r]
    x = torch.tensor([[float(v) for v in r[:64]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[64])) for r in rows], dtype=torch.long)
    return x, y


def to_patches(x):
    # x: [N, 64] row-major 8x8 images -> [N, 4, 16] tokens
    # tokens ordered top-left, top-right, bottom-left, bottom-right
    n = x.shape[0]
    img = x.reshape(n, 2, 4, 2, 4)           # (N, block_row, row_in, block_col, col_in)
    tok = img.permute(0, 1, 3, 2, 4)         # (N, block_row, block_col, row_in, col_in)
    return tok.reshape(n, 4, 16)


class Block(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))

    def split(self, z, b, t):
        return z.reshape(b, t, self.heads, self.dh).transpose(1, 2)

    def forward(self, h):
        b, t, d = h.shape
        x = self.ln1(h)
        q = self.split(self.q(x), b, t)
        k = self.split(self.k(x), b, t)
        v = self.split(self.v(x), b, t)
        att = torch.softmax(q @ k.transpose(-2, -1) / (self.dh ** 0.5), dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(b, t, d)
        h = h + self.o(ctx)
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.Sequential(Block(), Block())
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.norm(self.blocks(self.embed(tokens)))
        return self.head(h.reshape(h.shape[0], -1))


def main():
    torch.manual_seed(0)
    xtr, ytr = read("train.csv")
    xte, yte = read("test.csv")

    ptr = to_patches(xtr)
    patch_check = ptr[:, 1, :].sum().item()
    print(f"patch_check={patch_check:.4f}")

    model = TinyViT()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)

    n = ptr.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n)
        for start in range(0, n, 50):
            idx = perm[start:start + 50]
            opt.zero_grad()
            loss = loss_fn(model(ptr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(to_patches(xte)).argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
