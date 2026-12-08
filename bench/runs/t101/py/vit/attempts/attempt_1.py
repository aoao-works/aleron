import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, :64].reshape(-1, 8, 8)
    y = data[:, 64].astype(np.int64)
    return x, y


def to_patches(imgs):
    # imgs: [N, 8, 8] -> [N, 4, 16]; patches ordered TL, TR, BL, BR, each flattened row-major
    n = imgs.shape[0]
    p = imgs.reshape(n, 2, 4, 2, 4)          # (n, block_row, row_in, block_col, col_in)
    p = p.transpose(0, 1, 3, 2, 4)           # (n, block_row, block_col, row_in, col_in)
    return p.reshape(n, 4, 16)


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
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        att = torch.softmax(scores, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(b, t, d)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, 2)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))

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

    def forward(self, tokens):
        h = self.embed(tokens)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        return self.head(h.reshape(h.shape[0], 128))


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    train_x, train_y = load("train.csv")
    test_x, test_y = load("test.csv")

    train_tok = to_patches(train_x)
    test_tok = to_patches(test_x)

    patch_check = float(train_tok[:, 1, :].astype(np.float64).sum())
    print(f"patch_check={patch_check}")

    xtr = torch.tensor(train_tok, dtype=torch.float32)
    ytr = torch.tensor(train_y, dtype=torch.long)
    xte = torch.tensor(test_tok, dtype=torch.float32)
    yte = torch.tensor(test_y, dtype=torch.long)

    model = ViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    n = xtr.shape[0]
    batch = 50

    model.train()
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            logits = model(xtr[idx])
            loss = F.cross_entropy(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(xte).argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
