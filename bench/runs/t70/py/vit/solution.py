import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    imgs = data[:, :64].reshape(-1, 8, 8)
    labels = data[:, 64].astype(np.int64)
    return imgs, labels


def to_patches(imgs):
    # Order: top-left, top-right, bottom-left, bottom-right; each flattened row-major to 16 values.
    corners = [(0, 0), (0, 4), (4, 0), (4, 4)]
    parts = [imgs[:, r:r + 4, c:c + 4].reshape(-1, 16) for r, c in corners]
    return np.stack(parts, axis=1)  # [N, 4, 16]


train_imgs, train_labels = load("train.csv")
test_imgs, test_labels = load("test.csv")

train_tokens = to_patches(train_imgs)
test_tokens = to_patches(test_imgs)

patch_check = float(train_tokens[:, 1, :].sum())
print(f"patch_check={patch_check:.6f}")

X_train = torch.tensor(train_tokens, dtype=torch.float32)
y_train = torch.tensor(train_labels, dtype=torch.long)
X_test = torch.tensor(test_tokens, dtype=torch.float32)
y_test = torch.tensor(test_labels, dtype=torch.long)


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
        n, t, d = x.shape
        q = self.q(x).view(n, t, self.heads, self.head_dim).transpose(1, 2)  # [N, H, T, hd]
        k = self.k(x).view(n, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(n, t, self.heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # [N, H, T, T]
        weights = torch.softmax(scores, dim=-1)
        mixed = (weights @ v).transpose(1, 2).reshape(n, t, d)  # heads concatenated back to dim
        return self.out(mixed)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads=2)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, dim),
        )

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self, dim=32, tokens=4, classes=4):
        super().__init__()
        self.embed = nn.Linear(16, dim)
        self.blocks = nn.ModuleList([Block(dim), Block(dim)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(tokens * dim, classes)

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.head(h.reshape(h.shape[0], -1))


model = TinyViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

n_train = X_train.shape[0]
batch_size = 50
epochs = 20

for epoch in range(epochs):
    model.train()
    perm = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        idx = perm[start:start + batch_size]
        logits = model(X_train[idx])
        loss = F.cross_entropy(logits, y_train[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    preds = model(X_test).argmax(dim=1)
    test_acc = (preds == y_test).float().mean().item()

print(f"test_acc={test_acc:.6f}")
