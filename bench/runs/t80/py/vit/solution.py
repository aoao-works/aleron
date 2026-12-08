import csv
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        rows = []
        for row in reader:
            if not row:
                continue
            rows.append([float(v) for v in row])
    images = [r[:64] for r in rows]
    labels = [int(r[64]) for r in rows]
    return images, labels


def to_patches(images):
    # images: list of 64-value lists (8x8, row-major)
    # returns tensor [N, 4, 16]; patches ordered TL, TR, BL, BR; each flattened row-major
    x = torch.tensor(images, dtype=torch.float32).view(-1, 8, 8)
    tl = x[:, 0:4, 0:4].reshape(-1, 16)
    tr = x[:, 0:4, 4:8].reshape(-1, 16)
    bl = x[:, 4:8, 0:4].reshape(-1, 16)
    br = x[:, 4:8, 4:8].reshape(-1, 16)
    return torch.stack([tl, tr, bl, br], dim=1)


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
        b, t, d = x.shape
        h, hd = self.heads, self.head_dim
        q = self.q(x).view(b, t, h, hd).transpose(1, 2)  # [B, H, T, hd]
        k = self.k(x).view(b, t, h, hd).transpose(1, 2)
        v = self.v(x).view(b, t, h, hd).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)  # [B, H, T, T]
        weights = torch.softmax(scores, dim=-1)
        ctx = weights @ v  # [B, H, T, hd]
        ctx = ctx.transpose(1, 2).reshape(b, t, d)
        return self.out(ctx)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads=2)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 64)
        self.fc2 = nn.Linear(64, dim)

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(32), Block(32)])
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)  # [B, 4, 32]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        h = h.reshape(h.shape[0], -1)  # [B, 128]
        return self.head(h)


def main():
    torch.manual_seed(0)

    train_images, train_labels = read_csv("train.csv")
    test_images, test_labels = read_csv("test.csv")

    train_tokens = to_patches(train_images)
    test_tokens = to_patches(test_images)
    train_y = torch.tensor(train_labels, dtype=torch.long)
    test_y = torch.tensor(test_labels, dtype=torch.long)

    # patch 1 = top-right patch
    patch_check = float(train_tokens[:, 1, :].sum().item())
    print(f"patch_check={patch_check:.4f}")

    model = TinyViT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = train_tokens.shape[0]
    batch_size = 50
    epochs = 20

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = train_tokens[idx]
            yb = train_y[idx]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(test_tokens).argmax(dim=1)
    acc = (preds == test_y).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
