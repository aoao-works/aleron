import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = torch.tensor(data[:, :64], dtype=torch.float32).reshape(-1, 8, 8)
    y = torch.tensor(data[:, 64]).long()
    return x, y


def patches(x):
    # 8x8 image -> 2x2 grid of 4x4 patches, ordered TL, TR, BL, BR; each flattened row-major to 16 values.
    n = x.shape[0]
    p = x.reshape(n, 2, 4, 2, 4).permute(0, 1, 3, 2, 4)
    return p.reshape(n, 4, 16)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.out = nn.Linear(32, 32)

    def forward(self, h):
        n = h.shape[0]
        q = self.q(h).reshape(n, 4, 2, 16).permute(0, 2, 1, 3)
        k = self.k(h).reshape(n, 4, 2, 16).permute(0, 2, 1, 3)
        v = self.v(h).reshape(n, 4, 2, 16).permute(0, 2, 1, 3)
        scores = q @ k.transpose(-2, -1) / 4.0  # sqrt(16) = 4
        w = torch.softmax(scores, dim=-1)
        o = (w @ v).permute(0, 2, 1, 3).reshape(n, 4, 32)
        return self.out(o)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = Attention()
        self.ln2 = nn.LayerNorm(32)
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 32)

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.block1 = Block()
        self.block2 = Block()
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        h = self.block1(h)
        h = self.block2(h)
        h = self.norm(h)
        return self.head(h.reshape(-1, 128))


xtr, ytr = load("train.csv")
xte, yte = load("test.csv")
ttr = patches(xtr)
tte = patches(xte)
print(f"patch_check={ttr[:, 1, :].sum().item()}")

model = ViT()
opt = torch.optim.Adam(model.parameters(), lr=0.003)
n = ttr.shape[0]
for epoch in range(20):
    perm = torch.randperm(n)
    for i in range(0, n, 50):
        idx = perm[i:i + 50]
        loss = F.cross_entropy(model(ttr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

with torch.no_grad():
    pred = model(tte).argmax(dim=1)
    acc = (pred == yte).float().mean().item()
print(f"test_acc={acc}")
