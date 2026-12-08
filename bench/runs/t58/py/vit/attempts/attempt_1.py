import csv
import random

import torch
import torch.nn as nn


def load_csv(path):
    rows_x = []
    rows_y = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row:
                continue
            rows_x.append([float(v) for v in row[:64]])
            rows_y.append(int(float(row[64])))
    x = torch.tensor(rows_x, dtype=torch.float32).reshape(-1, 8, 8)
    y = torch.tensor(rows_y, dtype=torch.long)
    return x, y


def to_patches(img):
    # img: [N, 8, 8] -> [N, 4, 16]; patch order TL, TR, BL, BR; row-major within patch
    n = img.shape[0]
    p = img.reshape(n, 2, 4, 2, 4)          # (N, block_row, r, block_col, c)
    p = p.permute(0, 1, 3, 2, 4)            # (N, block_row, block_col, r, c)
    return p.reshape(n, 4, 16)


class Block(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))

    def forward(self, h):
        b, t, d = h.shape
        x = self.ln1(h)
        q = self.q(x).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        att = torch.softmax(scores, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, t, d)
        h = h + self.o(out)
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(32, 2), Block(32, 2)])
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        h = h.reshape(h.shape[0], 128)
        return self.head(h)


def main():
    torch.manual_seed(0)
    random.seed(0)

    train_img, train_y = load_csv("train.csv")
    test_img, test_y = load_csv("test.csv")

    train_tok = to_patches(train_img)
    test_tok = to_patches(test_img)

    patch1_sum = float(train_tok[:, 1, :].sum().item())
    if abs(patch1_sum - round(patch1_sum)) < 1e-6:
        patch1_sum = int(round(patch1_sum))
    print(f"patch_check={patch1_sum}")

    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = train_tok.shape[0]
    batch_size = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            logits = model(train_tok[idx])
            loss = loss_fn(logits, train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(test_tok).argmax(dim=1)
    acc = (preds == test_y).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
