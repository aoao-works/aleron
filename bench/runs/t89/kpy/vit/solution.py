import math
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)


def load_csv(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = torch.tensor(data[:, 0:64], dtype=torch.float32).reshape(-1, 8, 8)
    y = torch.tensor(data[:, 64], dtype=torch.long)
    return x, y


def to_patches(x):
    # x: [N, 8, 8] -> tokens [N, 4, 16]; order TL, TR, BL, BR; each patch flattened row-major
    tl = x[:, 0:4, 0:4].reshape(-1, 16)
    tr = x[:, 0:4, 4:8].reshape(-1, 16)
    bl = x[:, 4:8, 0:4].reshape(-1, 16)
    br = x[:, 4:8, 4:8].reshape(-1, 16)
    return torch.stack([tl, tr, bl, br], dim=1)


class Attention(nn.Module):
    def __init__(self, dim, heads, head_dim):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, h):
        batch, tokens, dim = h.shape
        q = self.q_proj(h).reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).reshape(batch, tokens, dim)
        return self.out_proj(out)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, 2, 16)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, dim),
        )

    def forward(self, h):
        h = h + self.attn(self.norm1(h))
        h = h + self.mlp(self.norm2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(32), Block(32)])
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        batch = h.shape[0]
        h = h.reshape(batch, 128)
        return self.head(h)


train_x, train_y = load_csv("train.csv")
test_x, test_y = load_csv("test.csv")

train_tokens = to_patches(train_x)
test_tokens = to_patches(test_x)

patch_check = train_tokens[:, 1, :].sum().item()
print(f"patch_check={patch_check}")

model = TinyViT()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()

num_train = train_tokens.shape[0]
batch_size = 50

for epoch in range(20):
    order = torch.randperm(num_train)
    for start in range(0, num_train, batch_size):
        idx = order[start:start + batch_size]
        logits = model(train_tokens[idx])
        loss = loss_fn(logits, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    test_logits = model(test_tokens)
    predictions = test_logits.argmax(dim=1)
    correct = (predictions == test_y).float().sum().item()
    test_acc = correct / test_y.shape[0]

print(f"test_acc={test_acc}")
