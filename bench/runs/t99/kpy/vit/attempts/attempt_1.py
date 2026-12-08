import numpy as np
import torch
import torch.nn as nn


def to_tokens(pixels):
    img = pixels.reshape(-1, 8, 8)
    tl = img[:, 0:4, 0:4].reshape(-1, 16)
    tr = img[:, 0:4, 4:8].reshape(-1, 16)
    bl = img[:, 4:8, 0:4].reshape(-1, 16)
    br = img[:, 4:8, 4:8].reshape(-1, 16)
    return torch.stack([tl, tr, bl, br], dim=1)


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    pixels = torch.tensor(data[:, 0:64], dtype=torch.float32)
    labels = torch.tensor(data[:, 64], dtype=torch.long)
    return to_tokens(pixels), labels


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(32, 32)
        self.wk = nn.Linear(32, 32)
        self.wv = nn.Linear(32, 32)
        self.wo = nn.Linear(32, 32)

    def forward(self, h):
        q = self.wq(h).reshape(-1, 4, 2, 16).transpose(1, 2)
        k = self.wk(h).reshape(-1, 4, 2, 16).transpose(1, 2)
        v = self.wv(h).reshape(-1, 4, 2, 16).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / 4.0
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v).transpose(1, 2).reshape(-1, 4, 32)
        return self.wo(out)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(32)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(32)
        self.fc1 = nn.Linear(32, 64)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(64, 32)

    def forward(self, h):
        h = h + self.attn(self.norm1(h))
        h = h + self.fc2(self.act(self.fc1(self.norm2(h))))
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


train_x, train_y = load("train.csv")
test_x, test_y = load("test.csv")

patch_check = train_x[:, 1, :].sum().item()
print(f"patch_check={patch_check}")

torch.manual_seed(0)
model = ViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()
n_train = train_x.shape[0]

for epoch in range(20):
    order = torch.randperm(n_train)
    for start in range(0, n_train, 50):
        idx = order[start:start + 50]
        logits = model(train_x[idx])
        loss = loss_fn(logits, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    pred = model(test_x).argmax(dim=1)
    acc = (pred == test_y).float().mean().item()
print(f"test_acc={acc}")
