import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = data[:, :64]
    y = data[:, 64].astype(np.int64)
    return X, y


def to_tokens(X):
    # X: [N, 64] row-major 8x8 images -> [N, 4, 16] tokens
    imgs = X.reshape(-1, 8, 8)
    patches = [
        imgs[:, 0:4, 0:4],  # top-left
        imgs[:, 0:4, 4:8],  # top-right
        imgs[:, 4:8, 0:4],  # bottom-left
        imgs[:, 4:8, 4:8],  # bottom-right
    ]
    return np.stack([p.reshape(-1, 16) for p in patches], axis=1)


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
        h, hd = self.heads, self.head_dim
        q = self.q(x).reshape(n, t, h, hd).transpose(1, 2)  # [N, H, T, hd]
        k = self.k(x).reshape(n, t, h, hd).transpose(1, 2)
        v = self.v(x).reshape(n, t, h, hd).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (hd ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(n, t, d)
        return self.out(o)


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

    def forward(self, x):
        h = self.embed(x)  # [N, 4, 32]
        for b in self.blocks:
            h = b(h)
        h = self.ln(h)
        return self.head(h.reshape(h.shape[0], 128))


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    tr_tokens = to_tokens(Xtr)  # [600, 4, 16]
    te_tokens = to_tokens(Xte)

    patch_check = float(tr_tokens[:, 1, :].sum())
    print(f"patch_check={patch_check:.4f}")

    Xt = torch.tensor(tr_tokens, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    Xe = torch.tensor(te_tokens, dtype=torch.float32)
    ye = torch.tensor(yte, dtype=torch.long)

    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)

    n = Xt.shape[0]
    bs = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            logits = model(Xt[idx])
            loss = F.cross_entropy(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xe).argmax(dim=1)
    acc = (pred == ye).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
