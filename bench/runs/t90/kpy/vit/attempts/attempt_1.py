import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    images = torch.tensor(data[:, :64], dtype=torch.float32)
    labels = torch.tensor(data[:, 64], dtype=torch.long)
    return images, labels


def to_patches(images):
    imgs = images.reshape(-1, 8, 8)
    top_left = imgs[:, 0:4, 0:4].reshape(-1, 16)
    top_right = imgs[:, 0:4, 4:8].reshape(-1, 16)
    bottom_left = imgs[:, 4:8, 0:4].reshape(-1, 16)
    bottom_right = imgs[:, 4:8, 4:8].reshape(-1, 16)
    return torch.stack([top_left, top_right, bottom_left, bottom_right], dim=1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 32)
        self.key = nn.Linear(32, 32)
        self.value = nn.Linear(32, 32)
        self.out = nn.Linear(32, 32)

    def forward(self, x):
        n, t, d = x.shape
        q = self.query(x).reshape(n, t, 2, 16).transpose(1, 2)
        k = self.key(x).reshape(n, t, 2, 16).transpose(1, 2)
        v = self.value(x).reshape(n, t, 2, 16).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / 4.0
        weights = torch.softmax(scores, dim=-1)
        mixed = (weights @ v).transpose(1, 2).reshape(n, t, 32)
        return self.out(mixed)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(32)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, h):
        h = h + self.attn(self.norm1(h))
        h = h + self.mlp(self.norm2(h))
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
        h = h.flatten(1)
        return self.head(h)


torch.manual_seed(0)

train_x, train_y = load("train.csv")
test_x, test_y = load("test.csv")
train_tokens = to_patches(train_x)
test_tokens = to_patches(test_x)

patch_check = float(train_tokens[:, 1, :].sum())
print(f"patch_check={patch_check}")

model = TinyViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()

n_train = train_tokens.shape[0]
batch_size = 50
for epoch in range(20):
    order = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        idx = order[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(train_tokens[idx]), train_y[idx])
        loss.backward()
        optimizer.step()

with torch.no_grad():
    predictions = model(test_tokens).argmax(dim=1)
    test_acc = (predictions == test_y).float().mean().item()

print(f"test_acc={test_acc:.4f}")
