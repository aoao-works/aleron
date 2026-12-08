import csv
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(v) for v in row] for row in reader if row]
    images = [r[:64] for r in rows]
    labels = [int(r[64]) for r in rows]
    return images, labels


def to_patches(images):
    # Each 8x8 image (row-major, 64 values) -> 4 patches of 4x4 (16 values each),
    # ordered top-left, top-right, bottom-left, bottom-right.
    out = []
    for img in images:
        grid = [img[r * 8:(r + 1) * 8] for r in range(8)]
        patches = []
        for pr in (0, 4):
            for pc in (0, 4):
                patch = []
                for r in range(pr, pr + 4):
                    patch.extend(grid[r][pc:pc + 4])
                patches.append(patch)
        out.append(patches)
    return out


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
        q = self.q(x).view(n, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(n, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(n, t, self.heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        ctx = (weights @ v).transpose(1, 2).contiguous().view(n, t, d)
        return self.out(ctx)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, 2)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 64)
        self.fc2 = nn.Linear(64, dim)

    def forward(self, h):
        h = h + self.attn(self.norm1(h))
        h = h + self.fc2(F.gelu(self.fc1(self.norm2(h))))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.Sequential(Block(32), Block(32))
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(4 * 32, 4)

    def forward(self, x):
        h = self.blocks(self.embed(x))
        h = self.norm(h)
        return self.head(h.reshape(h.shape[0], -1))


def main():
    train_imgs, train_labels = read_csv("train.csv")
    test_imgs, test_labels = read_csv("test.csv")

    train_patches = to_patches(train_imgs)
    test_patches = to_patches(test_imgs)

    # patch 1 = top-right patch
    patch_check = sum(sum(p[1]) for p in train_patches)
    print(f"patch_check={patch_check:.4f}")

    x_train = torch.tensor(train_patches, dtype=torch.float32)
    y_train = torch.tensor(train_labels, dtype=torch.long)
    x_test = torch.tensor(test_patches, dtype=torch.float32)
    y_test = torch.tensor(test_labels, dtype=torch.long)

    torch.manual_seed(0)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    n = x_train.shape[0]
    batch = 50

    model.train()
    for _ in range(20):
        perm = torch.randperm(n)
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            logits = model(x_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(x_test).argmax(dim=1)
        acc = (pred == y_test).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
