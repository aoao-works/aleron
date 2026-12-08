import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def read_csv(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    n = data.shape[0]
    x = torch.tensor(data[:, 0:64], dtype=torch.float32).reshape(n, 8, 8)
    y = torch.tensor(data[:, 64].astype(np.int64))
    return x, y


def make_patches(x):
    n = x.shape[0]
    tl = x[:, 0:4, 0:4].reshape(n, 16)
    tr = x[:, 0:4, 4:8].reshape(n, 16)
    bl = x[:, 4:8, 0:4].reshape(n, 16)
    br = x[:, 4:8, 4:8].reshape(n, 16)
    return torch.stack([tl, tr, bl, br], dim=1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(32, 32)
        self.wk = nn.Linear(32, 32)
        self.wv = nn.Linear(32, 32)
        self.wo = nn.Linear(32, 32)

    def forward(self, h):
        b = h.shape[0]
        q = self.wq(h).reshape(b, 4, 2, 16).transpose(1, 2)
        k = self.wk(h).reshape(b, 4, 2, 16).transpose(1, 2)
        v = self.wv(h).reshape(b, 4, 2, 16).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / 4.0
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).reshape(b, 4, 32)
        return self.wo(out)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(32)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(32)
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 32)

    def forward(self, h):
        h = h + self.attn(self.norm1(h))
        h = h + self.fc2(F.gelu(self.fc1(self.norm2(h))))
        return h


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.block1 = Block()
        self.block2 = Block()
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, patches):
        h = self.embed(patches)
        h = self.block1(h)
        h = self.block2(h)
        h = self.norm(h)
        h = h.reshape(h.shape[0], 128)
        return self.head(h)


torch.manual_seed(0)

train_x, train_y = read_csv("train.csv")
test_x, test_y = read_csv("test.csv")

train_patches = make_patches(train_x)
test_patches = make_patches(test_x)

patch_check = train_patches[:, 1, :].sum().item()
print(f"patch_check={patch_check}")

model = ViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()

n_train = train_patches.shape[0]
for epoch in range(20):
    perm = torch.randperm(n_train)
    for start in range(0, n_train, 50):
        idx = perm[start:start + 50]
        xb = train_patches[idx]
        yb = train_y[idx]
        logits = model(xb)
        loss = loss_fn(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

test_logits = model(test_patches)
test_acc = (test_logits.argmax(dim=1) == test_y).float().mean().item()

print(f"test_acc={test_acc}")
