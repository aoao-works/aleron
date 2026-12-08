import numpy as np
import torch
import torch.nn as nn


def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    pixels = data[:, :64].astype(np.float32)
    labels = data[:, 64].astype(np.int64)
    return pixels, labels


def to_patches(pixels):
    # pixels: [N, 64] row-major 8x8 images -> tokens [N, 4, 16]
    imgs = pixels.reshape(-1, 8, 8)
    tl = imgs[:, 0:4, 0:4].reshape(-1, 16)
    tr = imgs[:, 0:4, 4:8].reshape(-1, 16)
    bl = imgs[:, 4:8, 0:4].reshape(-1, 16)
    br = imgs[:, 4:8, 4:8].reshape(-1, 16)
    return np.stack([tl, tr, bl, br], axis=1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(32)
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.o = nn.Linear(32, 32)
        self.ln2 = nn.LayerNorm(32)
        self.mlp_in = nn.Linear(32, 64)
        self.mlp_out = nn.Linear(64, 32)

    def forward(self, h):
        x = self.ln1(h)
        n, t, d = x.shape
        q = self.q(x).reshape(n, t, 2, 16).transpose(1, 2)
        k = self.k(x).reshape(n, t, 2, 16).transpose(1, 2)
        v = self.v(x).reshape(n, t, 2, 16).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / 4.0
        att = torch.softmax(scores, dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).reshape(n, t, 32)
        h = h + self.o(out)
        m = self.mlp_out(torch.nn.functional.gelu(self.mlp_in(self.ln2(h))))
        return h + m


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 32)
        self.block1 = Block()
        self.block2 = Block()
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.embed(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.norm(h)
        h = h.flatten(1)
        return self.head(h)


def main():
    torch.manual_seed(0)
    train_pixels, train_labels = load("train.csv")
    test_pixels, test_labels = load("test.csv")

    train_tokens = to_patches(train_pixels)
    test_tokens = to_patches(test_pixels)
    patch_check = float(train_tokens[:, 1, :].sum())
    print(f"patch_check={patch_check}")

    x_train = torch.tensor(train_tokens / 16.0, dtype=torch.float32)
    y_train = torch.tensor(train_labels, dtype=torch.long)
    x_test = torch.tensor(test_tokens / 16.0, dtype=torch.float32)
    y_test = torch.tensor(test_labels, dtype=torch.long)

    model = TinyViT()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    n_train = x_train.shape[0]

    for epoch in range(20):
        model.train()
        order = torch.randperm(n_train)
        for start in range(0, n_train, 50):
            idx = order[start:start + 50]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(x_test).argmax(dim=1)
    acc = float((preds == y_test).float().mean())
    print(f"test_acc={acc}")


main()
