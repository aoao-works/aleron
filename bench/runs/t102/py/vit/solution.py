import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    pixels = data[:, :64].reshape(-1, 8, 8)
    labels = data[:, 64].astype(np.int64)
    return pixels, labels


def to_patches(imgs):
    # imgs: [N, 8, 8] -> [N, 4, 16]; patch order TL, TR, BL, BR; each patch flattened row-major
    n = imgs.shape[0]
    x = imgs.reshape(n, 2, 4, 2, 4)            # (N, row_block, row, col_block, col)
    x = x.transpose(0, 1, 3, 2, 4)              # (N, row_block, col_block, row, col)
    return x.reshape(n, 4, 16)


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
        b, t, d = x.shape
        q = self.q(x).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        att = F.softmax(scores, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(b, t, d)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads=2)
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


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.block1 = Block(32)
        self.block2 = Block(32)
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, tokens):
        h = self.embed(tokens)
        h = self.block1(h)
        h = self.block2(h)
        h = self.ln(h)
        h = h.reshape(h.shape[0], 128)
        return self.head(h)


def main():
    torch.manual_seed(0)

    train_imgs, train_labels = load("train.csv")
    test_imgs, test_labels = load("test.csv")

    train_tokens = to_patches(train_imgs)
    test_tokens = to_patches(test_imgs)

    patch_sum = float(train_tokens[:, 1, :].sum())
    if patch_sum == int(patch_sum):
        patch_sum = int(patch_sum)
    print(f"patch_check={patch_sum}")

    Xtr = torch.tensor(train_tokens, dtype=torch.float32)
    ytr = torch.tensor(train_labels, dtype=torch.long)
    Xte = torch.tensor(test_tokens, dtype=torch.float32)
    yte = torch.tensor(test_labels, dtype=torch.long)

    model = ViT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    batch = 50
    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(Xte).argmax(dim=1)
    acc = (preds == yte).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
