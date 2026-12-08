import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = data[:, :64].reshape(-1, 8, 8)
    y = data[:, 64].astype(np.int64)
    return X, y


def to_tokens(X):
    # quadrants in order: top-left, top-right, bottom-left, bottom-right
    tl = X[:, 0:4, 0:4].reshape(-1, 16)
    tr = X[:, 0:4, 4:8].reshape(-1, 16)
    bl = X[:, 4:8, 0:4].reshape(-1, 16)
    br = X[:, 4:8, 4:8].reshape(-1, 16)
    return np.stack([tl, tr, bl, br], axis=1)  # [N, 4, 16]


class Attention(nn.Module):
    def __init__(self, dim=32, heads=2):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.heads, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.heads, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.heads, self.hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.hd ** 0.5)
        att = torch.softmax(scores, dim=-1)
        out = torch.matmul(att, v)  # [B, heads, T, hd]
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o(out)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, 2)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, dim),
        )

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(32), Block(32)])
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
    np.random.seed(0)

    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    tok_tr = to_tokens(Xtr)
    tok_te = to_tokens(Xte)

    patch_check = float(tok_tr[:, 1, :].sum())
    print(f"patch_check={patch_check:.6f}")

    Ttr = torch.tensor(tok_tr, dtype=torch.float32)
    Ytr = torch.tensor(ytr, dtype=torch.long)
    Tte = torch.tensor(tok_te, dtype=torch.float32)
    Yte = torch.tensor(yte, dtype=torch.long)

    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = Ttr.shape[0]
    bs = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            logits = model(Ttr[idx])
            loss = loss_fn(logits, Ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(Tte).argmax(dim=1)
    acc = float((preds == Yte).float().mean())
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
