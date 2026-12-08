import copy
import sys

import numpy as np
import torch
import torch.nn as nn

IMG_SIDE = 12
N_PIX = IMG_SIDE * IMG_SIDE
N_TAB = 6
N_CLASSES = 5
BATCH_SIZE = 40
MAX_EPOCHS = 40
PATIENCE = 4
LR = 0.005


def load(path):
    try:
        data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    except OSError:
        print(f"error: cannot read {path}", file=sys.stderr)
        sys.exit(1)
    x_img = torch.from_numpy(data[:, :N_PIX]).reshape(-1, 1, IMG_SIDE, IMG_SIDE)
    x_tab = torch.from_numpy(data[:, N_PIX:N_PIX + N_TAB])
    y = torch.from_numpy(data[:, N_PIX + N_TAB]).long()
    return x_img, x_tab, y


class ImageBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(32 * (IMG_SIDE // 4) * (IMG_SIDE // 4), 48)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.flatten(1)
        return torch.relu(self.fc(x))


class TabularBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_TAB, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.img = ImageBranch()
        self.tab = TabularBranch()
        self.img_proj = nn.Linear(48, 64)
        self.head = nn.Linear(64 + 16, N_CLASSES)

    def forward(self, x_img, x_tab):
        h_img = torch.relu(self.img_proj(self.img(x_img)))
        h_tab = self.tab(x_tab)
        return self.head(torch.cat([h_img, h_tab], dim=1))


@torch.no_grad()
def accuracy(model, x_img, x_tab, y):
    model.eval()
    pred = model(x_img, x_tab).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    torch.manual_seed(0)

    tr_img, tr_tab, tr_y = load("train.csv")
    va_img, va_tab, va_y = load("val.csv")
    te_img, te_tab, te_y = load("test.csv")

    mean = tr_tab.mean(dim=0)
    std = tr_tab.std(dim=0)
    std = torch.where(std == 0, torch.ones_like(std), std)
    tr_tab = (tr_tab - mean) / std
    va_tab = (va_tab - mean) / std
    te_tab = (te_tab - mean) / std

    model = Fusion()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    n_train = tr_y.shape[0]
    best_val = -1.0
    best_epoch = 0
    best_state = None
    epochs_since_best = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train)
        batch_losses = []
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            opt.zero_grad()
            out = model(tr_img[idx], tr_tab[idx])
            loss = loss_fn(out, tr_y[idx])
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        mean_loss = float(np.mean(batch_losses))

        val_acc = accuracy(model, va_img, va_tab, va_y)
        print(f"epoch={epoch} loss={mean_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= PATIENCE:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, te_img, te_tab, te_y)
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
