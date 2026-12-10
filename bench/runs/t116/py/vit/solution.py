import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    d = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    imgs = d[:, :64].reshape(-1, 8, 8)
    labels = d[:, 64].astype(np.int64)
    return imgs, labels


def to_tokens(imgs):
    # [N, 8, 8] -> [N, 4, 16]; tokens ordered TL, TR, BL, BR, each flattened row-major
    t = torch.tensor(imgs, dtype=torch.float32)
    n = t.shape[0]
    t = t.view(n, 2, 4, 2, 4).permute(0, 1, 3, 2, 4).reshape(n, 4, 16)
    return t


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
        B, T, D = x.shape

        def split(z):
            return z.view(B, T, self.heads, self.dh).transpose(1, 2)

        q = split(self.q(x))
        k = split(self.k(x))
        v = split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        w = F.softmax(scores, dim=-1)
        c = (w @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(c)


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

    def forward(self, tok):
        h = self.embed(tok)
        for b in self.blocks:
            h = b(h)
        h = self.ln(h)
        h = h.reshape(h.shape[0], 4 * 32)
        return self.head(h)


def main():
    torch.manual_seed(0)

    train_imgs, train_labels = load("train.csv")
    test_imgs, test_labels = load("test.csv")

    train_tok = to_tokens(train_imgs)
    test_tok = to_tokens(test_imgs)
    ytr = torch.tensor(train_labels, dtype=torch.long)
    yte = torch.tensor(test_labels, dtype=torch.long)

    patch_sum = train_tok[:, 1, :].double().sum().item()
    print(f"patch_check={patch_sum:.4f}")

    model = TinyViT()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)

    n = train_tok.shape[0]
    batch = 50
    for e in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(train_tok[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(test_tok).argmax(dim=1)
    acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
