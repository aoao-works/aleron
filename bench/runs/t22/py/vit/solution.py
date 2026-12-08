import csv

import numpy as np
import torch
import torch.nn as nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [[float(v) for v in r] for r in reader if r]
    data = np.array(rows, dtype=np.float64)
    X = data[:, :64]
    y = data[:, 64].astype(np.int64)
    return X, y


def to_tokens(X):
    n = X.shape[0]
    img = X.reshape(n, 8, 8)
    patches = []
    for pr in (0, 4):
        for pc in (0, 4):
            patches.append(img[:, pr:pr + 4, pc:pc + 4].reshape(n, 16))
    # [N, 4, 16]: top-left, top-right, bottom-left, bottom-right
    return np.stack(patches, axis=1)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.o = nn.Linear(32, 32)

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, 2, 16).transpose(1, 2)
        k = self.k(x).view(b, t, 2, 16).transpose(1, 2)
        v = self.v(x).view(b, t, 2, 16).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / (16 ** 0.5), dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, t, 32)
        return self.o(out)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = Attn()
        self.ln2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return self.head(h.reshape(h.shape[0], 128))


def main():
    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    tok_tr_raw = to_tokens(Xtr)
    patch_check = tok_tr_raw[:, 1, :].sum()
    if abs(patch_check - round(patch_check)) < 1e-9:
        print(f"patch_check={int(round(patch_check))}")
    else:
        print(f"patch_check={patch_check}")

    # Scale pixels to roughly [0, 1] for stable training (uses training data only).
    scale = float(Xtr.max()) if Xtr.max() > 0 else 1.0
    tok_tr = torch.tensor(tok_tr_raw / scale, dtype=torch.float32)
    tok_te = torch.tensor(to_tokens(Xte) / scale, dtype=torch.float32)
    y_tr = torch.tensor(ytr, dtype=torch.long)
    y_te = torch.tensor(yte, dtype=torch.long)

    torch.manual_seed(0)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    n = tok_tr.shape[0]

    model.train()
    for _ in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            opt.zero_grad()
            loss = loss_fn(model(tok_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(tok_te).argmax(dim=1)
    acc = (pred == y_te).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
