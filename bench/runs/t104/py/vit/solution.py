import csv
import math

import torch
import torch.nn as nn


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [r for r in reader if r]
    pixels = [[float(v) for v in r[:64]] for r in rows]
    labels = [int(float(r[64])) for r in rows]
    return pixels, labels


def to_tokens(pixels):
    # Four 4x4 patches per 8x8 image: top-left, top-right, bottom-left, bottom-right.
    # Each patch is flattened row-major into 16 values -> [N, 4, 16].
    tokens = []
    for img in pixels:
        grid = [img[r * 8:(r + 1) * 8] for r in range(8)]
        toks = []
        for pr in (0, 4):
            for pc in (0, 4):
                patch = []
                for r in range(4):
                    patch.extend(grid[pr + r][pc:pc + 4])
                toks.append(patch)
        tokens.append(toks)
    return tokens


class Attn(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape

        def split(t):
            return t.view(B, T, self.heads, self.hd).transpose(1, 2)

        q = split(self.q(x))
        k = split(self.k(x))
        v = split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)
        att = torch.softmax(scores, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(out)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = Attn(32, 2)
        self.ln2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.Sequential(Block(), Block())
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.blocks(self.embed(x))
        h = self.ln(h)
        return self.head(h.reshape(h.shape[0], -1))


def main():
    torch.manual_seed(0)
    tr_pix, tr_lab = read_csv("train.csv")
    te_pix, te_lab = read_csv("test.csv")
    Xtr = torch.tensor(to_tokens(tr_pix), dtype=torch.float32)
    Xte = torch.tensor(to_tokens(te_pix), dtype=torch.float32)
    ytr = torch.tensor(tr_lab, dtype=torch.long)
    yte = torch.tensor(te_lab, dtype=torch.long)

    patch_sum = float(Xtr[:, 1, :].sum())
    print(f"patch_check={patch_sum:.4f}")

    model = ViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    n = Xtr.shape[0]
    for _ in range(20):
        model.train()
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
    acc = (pred == yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
