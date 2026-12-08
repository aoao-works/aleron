import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = data[:, :64].reshape(-1, 8, 8)
    y = data[:, 64].astype(np.int64)
    return X, y


def to_patches(X):
    # X: [N, 8, 8] -> tokens [N, 4, 16]; order TL, TR, BL, BR; each patch row-major
    tl = X[:, 0:4, 0:4]
    tr = X[:, 0:4, 4:8]
    bl = X[:, 4:8, 0:4]
    br = X[:, 4:8, 4:8]
    P = np.stack([tl, tr, bl, br], axis=1)  # [N, 4, 4, 4]
    return P.reshape(-1, 4, 16)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.o = nn.Linear(32, 32)

    def forward(self, h):
        B, T, _ = h.shape

        def split(x):
            return x.reshape(B, T, 2, 16).transpose(1, 2)  # [B, 2 heads, T, 16]

        q = split(self.q(h))
        k = split(self.k(h))
        v = split(self.v(h))
        scores = q @ k.transpose(-2, -1) / (16 ** 0.5)
        att = torch.softmax(scores, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, 32)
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
        h = self.embed(x)  # [B, 4, 32]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h).reshape(h.shape[0], 128)
        return self.head(h)


def main():
    Xtr, ytr = load("train.csv")
    Xte, yte = load("test.csv")

    tr_tokens = to_patches(Xtr)
    te_tokens = to_patches(Xte)

    patch_check = float(tr_tokens[:, 1, :].sum())
    print(f"patch_check={patch_check}")

    Xtr_t = torch.tensor(tr_tokens, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.int64)
    Xte_t = torch.tensor(te_tokens, dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.int64)

    torch.manual_seed(0)
    model = TinyViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)

    n = Xtr_t.shape[0]
    batch = 50
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(Xtr_t[idx]), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xte_t).argmax(dim=1)
        acc = (pred == yte_t).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
