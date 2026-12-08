import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.out = nn.Linear(32, 32)

    def forward(self, h):
        B, T, C = h.shape
        q = self.q(h).reshape(B, T, 2, 16).permute(0, 2, 1, 3)
        k = self.k(h).reshape(B, T, 2, 16).permute(0, 2, 1, 3)
        v = self.v(h).reshape(B, T, 2, 16).permute(0, 2, 1, 3)
        scores = (q @ k.transpose(2, 3)) / 4.0
        w = F.softmax(scores, dim=3)
        o = (w @ v).permute(0, 2, 1, 3).reshape(B, T, C)
        return self.out(o)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = Attention()
        self.ln2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block() for _ in range(2)])
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        B = h.shape[0]
        flat = h.reshape(B, 128)
        return self.head(flat)


def patches(x):
    # x: [N, 64] row-major 8x8 images -> [N, 4, 16]; tokens TL, TR, BL, BR
    N = x.shape[0]
    img = x.reshape(N, 2, 4, 2, 4)
    p = img.permute(0, 1, 3, 2, 4)
    return p.reshape(N, 4, 16)


def train(model, x, y):
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    n = x.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            xb = x[idx]
            yb = y[idx]
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()


def accuracy(model, x, y):
    logits = model(x)
    return (logits.argmax(1) == y).float().mean().item()


def main():
    d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=65
    x = torch.tensor(d[:, :64])
    y = torch.tensor(d[:, 64]).long()
    d = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=65
    xt = torch.tensor(d[:, :64])
    yt = torch.tensor(d[:, 64]).long()

    ptr = patches(x)
    print(f"patch_check={ptr[:, 1, :].sum().item()}")

    model = ViT()
    train(model, ptr, y)
    acc = accuracy(model, patches(xt), yt)
    print(f"test_acc={acc}")


main()
