"""Image + tabular fusion classifier.

Data: train.csv / val.csv / test.csv, a header line, then per row:
  144 pixel columns p0..p143 (a 12x12 image, row-major), 6 tabular features f0..f5, label (0..4).
"""
import copy
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE = 12
N_PIX = SIDE * SIDE
N_FEAT = 6
N_CLASSES = 5
BATCH = 40
MAX_EPOCHS = 40
PATIENCE = 4
LR = 0.005


def load(name):
    try:
        d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    except OSError as ex:
        print(f"error: cannot read {name}: {ex}")
        sys.exit(1)
    img = torch.tensor(d[:, :N_PIX]).reshape(-1, 1, SIDE, SIDE)
    feat = torch.tensor(d[:, N_PIX:N_PIX + N_FEAT])
    label = torch.tensor(d[:, N_PIX + N_FEAT]).long()
    return img, feat, label


class ImageBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        # 12x12 -> pool -> 6x6 -> pool -> 3x3
        self.out = nn.Linear(32 * (SIDE // 4) * (SIDE // 4), 48)

    def forward(self, x):
        x = self.pool(F.relu(self.c1(x)))
        x = self.pool(F.relu(self.c2(x)))
        return F.relu(self.out(x.flatten(1)))


class TabBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_FEAT, 32)
        self.fc2 = nn.Linear(32, 16)

    def forward(self, f):
        return F.relu(self.fc2(F.relu(self.fc1(f))))


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = ImageBranch()
        self.tab = TabBranch()
        self.img_proj = nn.Linear(48, 64)
        self.tab_proj = nn.Linear(16, 64)
        self.head = nn.Linear(64, N_CLASSES)

    def forward(self, img, feat):
        h = F.relu(self.img_proj(self.image(img)) + self.tab_proj(self.tab(feat)))
        return self.head(h)


def accuracy(model, img, feat, y):
    with torch.no_grad():
        return (model(img, feat).argmax(1) == y).float().mean().item()


def train_epoch(model, opt, img, feat, y):
    perm = torch.randperm(len(y))
    total, nb = 0.0, 0
    for i in range(0, len(y) - BATCH + 1, BATCH):
        idx = perm[i:i + BATCH]
        loss = F.cross_entropy(model(img[idx], feat[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        nb += 1
    return total / max(nb, 1)


def main():
    torch.manual_seed(0)
    tr_img, tr_feat, tr_y = load("train.csv")
    va_img, va_feat, va_y = load("val.csv")
    te_img, te_feat, te_y = load("test.csv")

    mu, sd = tr_feat.mean(0), tr_feat.std(0) + 1e-6
    tr_feat, va_feat, te_feat = (tr_feat - mu) / sd, (va_feat - mu) / sd, (te_feat - mu) / sd

    model = FusionNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_acc, best_epoch, best_state, since_best = -1.0, -1, None, 0
    for epoch in range(MAX_EPOCHS):
        loss = train_epoch(model, opt, tr_img, tr_feat, tr_y)
        val_acc = accuracy(model, va_img, va_feat, va_y)
        print(f"epoch={epoch} loss={loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_epoch, since_best = val_acc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={accuracy(model, te_img, te_feat, te_y):.4f}")


if __name__ == "__main__":
    main()
