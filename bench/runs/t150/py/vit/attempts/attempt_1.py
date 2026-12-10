import csv
import math

import torch
import torch.nn as nn


def load(name):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[float(v) for v in row] for row in reader if row]
    return torch.tensor(rows, dtype=torch.float32)


def to_tokens(pixels):
    # pixels: [N, 64] row-major 8x8 images -> [N, 4, 16] tokens (TL, TR, BL, BR)
    n = pixels.shape[0]
    img = pixels.reshape(n, 2, 4, 2, 4)
    return img.permute(0, 1, 3, 2, 4).reshape(n, 4, 16)


class Block(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))

    def forward(self, x):
        b, t, d = x.shape
        y = self.ln1(x)
        q = self.q(y).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(y).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(y).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim), dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.out(ctx)
        x = x + self.mlp(self.ln2(x))
        return x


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
        h = self.block2(self.block1(h))
        h = self.norm(h).reshape(tokens.shape[0], -1)
        return self.head(h)


def main():
    train = load("train.csv")
    test = load("test.csv")
    Xtr = to_tokens(train[:, :64])
    ytr = train[:, 64].long()
    Xte = to_tokens(test[:, :64])
    yte = test[:, 64].long()

    patch_check = Xtr[:, 1, :].sum().item()
    print(f"patch_check={patch_check}")

    torch.manual_seed(0)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(dim=1)
    print(f"test_acc={(pred == yte).float().mean().item()}")


if __name__ == "__main__":
    main()
