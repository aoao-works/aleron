import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = torch.tensor(data[:, :64], dtype=torch.float32)
    y = torch.tensor(data[:, 64], dtype=torch.long)
    return X, y


def make_tokens(X):
    img = X.reshape(-1, 8, 8)
    tl = img[:, 0:4, 0:4].reshape(-1, 16)
    tr = img[:, 0:4, 4:8].reshape(-1, 16)
    bl = img[:, 4:8, 0:4].reshape(-1, 16)
    br = img[:, 4:8, 4:8].reshape(-1, 16)
    return torch.stack([tl, tr, bl, br], dim=1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.wq = nn.Linear(32, 32)
        self.wk = nn.Linear(32, 32)
        self.wv = nn.Linear(32, 32)
        self.wo = nn.Linear(32, 32)
        self.ln2 = nn.LayerNorm(32)
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 32)

    def forward(self, h):
        B = h.shape[0]
        x = self.ln1(h)
        q = self.wq(x).reshape(B, 4, 2, 16).transpose(1, 2)
        k = self.wk(x).reshape(B, 4, 2, 16).transpose(1, 2)
        v = self.wv(x).reshape(B, 4, 2, 16).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(16)
        att = torch.softmax(scores, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, 4, 32)
        h = h + self.wo(out)
        h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h


class TinyViT(nn.Module):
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
        h = h.reshape(h.shape[0], 128)
        return self.head(h)


X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

tok_train = make_tokens(X_train)
tok_test = make_tokens(X_test)

patch_check = tok_train[:, 1, :].sum().item()
print(f"patch_check={patch_check}")

model = TinyViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
n_train = tok_train.shape[0]

for epoch in range(20):
    perm = torch.randperm(n_train)
    for start in range(0, n_train, 50):
        idx = perm[start:start + 50]
        optimizer.zero_grad()
        loss = F.cross_entropy(model(tok_train[idx]), y_train[idx])
        loss.backward()
        optimizer.step()

with torch.no_grad():
    pred = model(tok_test).argmax(dim=1)
    test_acc = (pred == y_test).float().mean().item()

print(f"test_acc={test_acc}")
