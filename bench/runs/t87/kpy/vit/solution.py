import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def patches(x):
    # x: [N, 64] row-major 8x8 images -> [N, 4, 16] tokens in order TL, TR, BL, BR
    n = x.shape[0]
    img = x.reshape(n, 2, 4, 2, 4)
    img = img.permute(0, 1, 3, 2, 4)
    return img.reshape(n, 4, 16)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.wq = nn.Linear(32, 32)
        self.wk = nn.Linear(32, 32)
        self.wv = nn.Linear(32, 32)
        self.wo = nn.Linear(32, 32)
        self.ln2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, h):
        B, T, C = h.shape
        a = self.ln1(h)
        q = self.wq(a).reshape(B, T, 2, 16).permute(0, 2, 1, 3)
        k = self.wk(a).reshape(B, T, 2, 16).permute(0, 2, 1, 3)
        v = self.wv(a).reshape(B, T, 2, 16).permute(0, 2, 1, 3)
        s = torch.softmax(q @ k.transpose(2, 3) / 4.0, dim=-1)
        o = (s @ v).permute(0, 2, 1, 3).reshape(B, T, 32)
        h = h + self.wo(o)
        h = h + self.mlp(self.ln2(h))
        return h


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.b1 = Block()
        self.b2 = Block()
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.norm(h)
        B, T, C = h.shape
        return self.head(h.reshape(B, T * C))


def main():
    d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=65
    x = torch.tensor(d[:, :64])
    y = torch.tensor(d[:, 64]).long()
    t = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)  # cols=65
    tx = torch.tensor(t[:, :64])
    ty = torch.tensor(t[:, 64]).long()

    tok = patches(x)
    print(f"patch_check={tok[:, 1, :].sum().item()}")
    tt = patches(tx)

    model = ViT()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    loader = DataLoader(TensorDataset(tok, y), batch_size=50, shuffle=True)
    for epoch in range(20):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(tt)
        acc = (logits.argmax(1) == ty).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
