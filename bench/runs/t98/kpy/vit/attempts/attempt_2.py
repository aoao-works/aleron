import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    pixels = data[:, :64]
    labels = data[:, 64]
    return pixels, labels


def to_patches(pixels):
    n = pixels.shape[0]
    imgs = pixels.reshape(n, 8, 8)
    # 4x4 patches in order: top-left, top-right, bottom-left, bottom-right
    top_left = imgs[:, 0:4, 0:4].reshape(n, 16)
    top_right = imgs[:, 0:4, 4:8].reshape(n, 16)
    bottom_left = imgs[:, 4:8, 0:4].reshape(n, 16)
    bottom_right = imgs[:, 4:8, 4:8].reshape(n, 16)
    return np.stack([top_left, top_right, bottom_left, bottom_right], axis=1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.out = nn.Linear(32, 32)

    def forward(self, x):
        n, t, d = x.shape
        q = self.q(x).reshape(n, t, 2, 16).transpose(1, 2)
        k = self.k(x).reshape(n, t, 2, 16).transpose(1, 2)
        v = self.v(x).reshape(n, t, 2, 16).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / 4.0
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(weights, v)
        merged = mixed.transpose(1, 2).reshape(n, t, 32)
        return self.out(merged)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = Attention()
        self.ln2 = nn.LayerNorm(32)
        self.fc1 = nn.Linear(32, 64)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(64, 32)

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.fc2(self.act(self.fc1(self.ln2(h))))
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
        n = h.shape[0]
        return self.head(h.reshape(n, 128))


train_pixels, train_labels = load("train.csv")
test_pixels, test_labels = load("test.csv")

train_tokens = torch.tensor(to_patches(train_pixels), dtype=torch.float32)
test_tokens = torch.tensor(to_patches(test_pixels), dtype=torch.float32)
train_y = torch.tensor(train_labels, dtype=torch.long)
test_y = torch.tensor(test_labels, dtype=torch.long)

patch_check = to_patches(train_pixels)[:, 1, :].sum()
print(f"patch_check={patch_check}")

model = TinyViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()

n_train = train_tokens.shape[0]
for epoch in range(20):
    order = torch.randperm(n_train)
    for start in range(0, n_train, 50):
        idx = order[start:start + 50]
        optimizer.zero_grad()
        loss = loss_fn(model(train_tokens[idx]), train_y[idx])
        loss.backward()
        optimizer.step()

with torch.no_grad():
    logits = model(test_tokens)
    predictions = torch.argmax(logits, dim=1)
    test_acc = (predictions == test_y).float().mean().item()

print(f"test_acc={test_acc}")
