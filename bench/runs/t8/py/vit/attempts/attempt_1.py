import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64)
    X = data[:, :64].reshape(-1, 8, 8)
    y = data[:, 64].astype(np.int64)
    return X, y


def patches(X):
    tl = X[:, 0:4, 0:4]
    tr = X[:, 0:4, 4:8]
    bl = X[:, 4:8, 0:4]
    br = X[:, 4:8, 4:8]
    t = np.stack([tl, tr, bl, br], axis=1)  # N, 4 tokens, 4, 4
    return t.reshape(t.shape[0], 4, 16)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.o = nn.Linear(32, 32)

    def forward(self, x):
        n, t, _ = x.shape
        q = self.q(x).view(n, t, 2, 16).transpose(1, 2)  # N, heads, T, 16
        k = self.k(x).view(n, t, 2, 16).transpose(1, 2)
        v = self.v(x).view(n, t, 2, 16).transpose(1, 2)
        s = q @ k.transpose(-2, -1) / 4.0  # sqrt(16)
        a = torch.softmax(s, dim=-1)
        out = (a @ v).transpose(1, 2).reshape(n, t, 32)
        return self.o(out)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.attn = Attn()
        self.ln2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.lnf = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = b(h)
        h = self.lnf(h).reshape(h.shape[0], 128)
        return self.head(h)


def main():
    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    tr_tok = patches(Xtr)
    te_tok = patches(Xte)
    patch_check = tr_tok[:, 1, :].sum()
    print(f"patch_check={patch_check:.4f}")

    torch.manual_seed(0)
    np.random.seed(0)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    Xt = torch.tensor(tr_tok.astype(np.float32))
    yt = torch.tensor(ytr)
    n = Xt.shape[0]
    bs = 50

    model.train()
    for _ in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()

    model.eval()
    Xe = torch.tensor(te_tok.astype(np.float32))
    ye = torch.tensor(yte)
    with torch.no_grad():
        pred = model(Xe).argmax(dim=1)
        acc = (pred == ye).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
