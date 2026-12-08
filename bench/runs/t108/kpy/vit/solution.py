import csv
import math
import torch
import torch.nn as nn

torch.manual_seed(0)


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = []
        labels = []
        for row in reader:
            rows.append([float(v) for v in row[:64]])
            labels.append(int(row[64]))
    x = torch.tensor(rows, dtype=torch.float32).reshape(len(rows), 8, 8)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y


def to_patches(x):
    # [N, 8, 8] -> [N, 2, 4, 2, 4] -> [N, 2, 2, 4, 4] -> [N, 4, 16]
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
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(16)
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(weights, v)
        mixed = mixed.permute(0, 2, 1, 3).reshape(n, 4, 32)
        return self.out(mixed)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = Attention()
        self.ln2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(
            nn.Linear(32, 64),
            nn.GELU(),
            nn.Linear(64, 32),
        )

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.block1 = Block()
        self.block2 = Block()
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, patches):
        n = patches.shape[0]
        h = self.embed(patches)
        h = self.block1(h)
        h = self.block2(h)
        h = self.ln(h).reshape(n, 128)
        return self.head(h)


x_train, y_train = load("train.csv")
x_test, y_test = load("test.csv")

patches_train = to_patches(x_train)
patch_sum = patches_train[:, 1, :].sum().item()
print(f"patch_check={patch_sum}")

patches_test = to_patches(x_test)

model = TinyViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()

n_train = patches_train.shape[0]
batch_size = 50
for epoch in range(20):
    model.train()
    order = torch.randperm(n_train)
    for start in range(0, n_train, batch_size):
        idx = order[start:start + batch_size]
        optimizer.zero_grad()
        logits = model(patches_train[idx])
        loss = loss_fn(logits, y_train[idx])
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    logits = model(patches_test)
    pred = logits.argmax(dim=1)
    correct = (pred == y_test).sum().item()
acc = correct / patches_test.shape[0]
print(f"test_acc={acc}")
