import csv
import math

import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if r]
    X = torch.tensor([[float(v) for v in r[:64]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[-1])) for r in rows], dtype=torch.long)
    return X, y


def patchify(X):
    # [N, 64] -> [N, 8, 8] -> [N, 2, 4, 2, 4] (block_row, row_in, block_col, col_in)
    # permute to (block_row, block_col, row_in, col_in) so token order is TL, TR, BL, BR
    n = X.shape[0]
    img = X.reshape(n, 8, 8)
    blocks = img.reshape(n, 2, 4, 2, 4).permute(0, 1, 3, 2, 4)
    return blocks.reshape(n, 4, 16)


class Block(nn.Module):
    def __init__(self, d=32, heads=2, hidden=64):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def attention(self, x):
        B, T, D = x.shape

        def split(t):
            return t.reshape(B, T, self.heads, self.head_dim).transpose(1, 2)

        q = split(self.q(x))
        k = split(self.k(x))
        v = split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(out)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.block1 = Block()
        self.block2 = Block()
        self.norm = nn.LayerNorm(32)
        self.classifier = nn.Linear(128, 4)

    def forward(self, patches):
        h = self.embed(patches)
        h = self.block1(h)
        h = self.block2(h)
        h = self.norm(h).reshape(h.shape[0], -1)
        return self.classifier(h)


def main():
    torch.manual_seed(0)

    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    ptr = patchify(Xtr)
    pte = patchify(Xte)

    patch_check = ptr[:, 1, :].sum().item()
    print(f"patch_check={patch_check:.6f}")

    model = TinyViT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = ptr.shape[0]
    batch_size = 50
    for _ in range(20):
        model.train()
        order = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            logits = model(ptr[idx])
            loss = loss_fn(logits, ytr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(pte).argmax(dim=1)
    acc = (preds == yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
