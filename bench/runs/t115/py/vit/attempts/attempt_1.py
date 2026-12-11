import csv

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    data = [[float(v) for v in r] for r in rows[1:]]
    x = torch.tensor([r[:-1] for r in data], dtype=torch.float32)
    y = torch.tensor([int(r[-1]) for r in data], dtype=torch.long)
    return x, y


def to_patches(x):
    # x: [N, 64] row-major 8x8 images -> [N, 4, 16]
    # tokens ordered TL, TR, BL, BR; each patch flattened row-major
    n = x.shape[0]
    img = x.view(n, 2, 4, 2, 4)           # [N, row_block, r, col_block, c]
    img = img.permute(0, 1, 3, 2, 4)      # [N, row_block, col_block, r, c]
    return img.reshape(n, 4, 16)


class SelfAttention(nn.Module):
    def __init__(self, dim=32, heads=2):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, h):
        b, t, d = h.shape
        def split(z):
            return z.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        w = torch.softmax(scores, dim=-1)
        ctx = (w @ v).transpose(1, 2).reshape(b, t, d)
        return self.out(ctx)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads=2)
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
        self.blocks = nn.ModuleList([Block(32), Block(32)])
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h).flatten(1)
        return self.head(h)


def main():
    torch.manual_seed(0)
    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

    tok_train = to_patches(x_train)
    tok_test = to_patches(x_test)
    print(f"patch_check={tok_train[:, 1, :].sum().item():.4f}")

    model = TinyViT()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)

    n = tok_train.shape[0]
    batch = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(tok_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(tok_test).argmax(dim=1)
        acc = (pred == y_test).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
