import csv
import math

import torch
import torch.nn as nn


def load_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if r]
    X = torch.tensor([[float(v) for v in r[:64]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[-1])) for r in rows], dtype=torch.long)
    return X, y


def make_tokens(X):
    # X: [N, 64] row-major 8x8 images -> tokens [N, 4, 16]
    imgs = X.reshape(-1, 8, 8)
    patches = [
        imgs[:, 0:4, 0:4],   # top-left
        imgs[:, 0:4, 4:8],   # top-right
        imgs[:, 4:8, 0:4],   # bottom-left
        imgs[:, 4:8, 4:8],   # bottom-right
    ]
    return torch.stack([p.reshape(-1, 16) for p in patches], dim=1)


class Block(nn.Module):
    def __init__(self, d=32, heads=2, hidden=64):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.wo = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x):
        B, T, D = x.shape
        y = self.ln1(x)
        q = self.wq(y).reshape(B, T, self.heads, self.dh).transpose(1, 2)
        k = self.wk(y).reshape(B, T, self.heads, self.dh).transpose(1, 2)
        v = self.wv(y).reshape(B, T, self.heads, self.dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        att = torch.softmax(scores, dim=-1)
        out = torch.matmul(att, v)  # [B, heads, T, dh]
        out = out.transpose(1, 2).reshape(B, T, D)
        x = x + self.wo(out)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(32, 2, 64), Block(32, 2, 64)])
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(4 * 32, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        for b in self.blocks:
            h = b(h)
        h = self.ln(h)
        h = h.reshape(h.shape[0], -1)
        return self.head(h)


def main():
    Xtr, ytr = load_csv("train.csv")
    Xte, yte = load_csv("test.csv")

    tr_tokens = make_tokens(Xtr)
    te_tokens = make_tokens(Xte)

    patch_check = tr_tokens[:, 1, :].sum().item()
    print(f"patch_check={patch_check}")

    torch.manual_seed(0)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    N = tr_tokens.shape[0]
    batch = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            logits = model(tr_tokens[idx])
            loss = loss_fn(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(te_tokens).argmax(dim=1)
        acc = (preds == yte).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
