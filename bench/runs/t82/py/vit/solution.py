import csv
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def find_file(name):
    if os.path.exists(name):
        return name
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if os.path.exists(here):
        return here
    return name


def load_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if "label" in header:
            label_idx = header.index("label")
        else:
            label_idx = len(header) - 1
        pixel_idx = [i for i in range(len(header)) if i != label_idx]
        pixel_idx = pixel_idx[:64]
        images = []
        labels = []
        for row in reader:
            if not row:
                continue
            images.append([float(row[i]) for i in pixel_idx])
            labels.append(int(float(row[label_idx])))
    x = torch.tensor(images, dtype=torch.float32).reshape(-1, 8, 8)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y


def to_patches(x):
    # x: [N, 8, 8] -> [N, 4, 16]; patch order TL, TR, BL, BR; each flattened row-major.
    n = x.shape[0]
    p = x.reshape(n, 2, 4, 2, 4).permute(0, 1, 3, 2, 4)  # [N, rowblock, colblock, 4, 4]
    return p.reshape(n, 4, 16).contiguous()


class Attention(nn.Module):
    def __init__(self, dim=32, heads=2):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, h):
        b, t, d = h.shape
        q = self.q(h).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(h).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(b, t, d)
        return self.out(out)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads=2)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, dim))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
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
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return self.head(h.reshape(h.shape[0], -1))


def main():
    torch.manual_seed(0)

    train_x, train_y = load_csv(find_file("train.csv"))
    test_x, test_y = load_csv(find_file("test.csv"))

    train_tokens = to_patches(train_x)
    test_tokens = to_patches(test_x)

    patch_check = train_tokens[:, 1, :].sum().item()
    print(f"patch_check={patch_check:.4f}")

    model = TinyViT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    n = train_tokens.shape[0]
    batch_size = 50
    epochs = 20

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            logits = model(train_tokens[idx])
            loss = F.cross_entropy(logits, train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(test_tokens).argmax(dim=1)
        correct = (preds == test_y).sum().item()
    acc = correct / test_y.shape[0]
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
