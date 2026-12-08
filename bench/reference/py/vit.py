import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
tr = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
te = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)


def patches(d):
    x = torch.tensor(d[:, :64]).reshape(-1, 2, 4, 2, 4)      # [N, pr, r, pc, c]
    return x.permute(0, 1, 3, 2, 4).reshape(-1, 4, 16)       # [N, pr*2+pc, r*4+c]


xtr, ytr = patches(tr), torch.tensor(tr[:, 64]).long()
xte, yte = patches(te), torch.tensor(te[:, 64]).long()
print(f"patch_check={xtr[:, 1].sum().item():.4f}")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(32), nn.LayerNorm(32)
        self.q, self.k, self.v, self.o = (nn.Linear(32, 32) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(32, 64), nn.Linear(64, 32)

    def attn(self, h):
        B, T, _ = h.shape
        split = lambda t: t.reshape(B, T, 2, 16).transpose(1, 2)
        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(16), dim=-1)
        return self.o((a @ v).transpose(1, 2).reshape(B, T, 32))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.b1, self.b2 = Block(), Block()
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(4 * 32, 4)

    def forward(self, x):
        h = self.b2(self.b1(self.embed(x)))
        return self.head(self.ln(h).flatten(1))


model = ViT()
opt = torch.optim.Adam(model.parameters(), lr=0.003)
for e in range(20):
    perm = torch.randperm(len(xtr))
    for i in range(0, len(xtr), 50):
        idx = perm[i:i + 50]
        loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    print(f"test_acc={(model(xte).argmax(1) == yte).float().mean().item():.4f}")
