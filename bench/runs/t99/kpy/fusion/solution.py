import numpy as np
import torch
import torch.nn as nn

def load(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    images = data[:, 0:144].reshape(-1, 1, 12, 12) / 255.0
    tab = data[:, 144:150]
    labels = data[:, 150].astype(np.int64)
    return images, tab, labels


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.img_fc = nn.Linear(32 * 3 * 3, 48)
        self.tab = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.img_proj = nn.Linear(48, 64)
        self.head = nn.Linear(64 + 16, 5)

    def forward(self, img, tab):
        x = self.pool(torch.relu(self.conv1(img)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.reshape(x.shape[0], -1)
        x = torch.relu(self.img_fc(x))
        x = torch.relu(self.img_proj(x))
        t = self.tab(tab)
        return self.head(torch.cat([x, t], dim=1))


def accuracy(model, img, tab, y):
    model.eval()
    with torch.no_grad():
        out = model(img, tab)
        pred = out.argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    TRAIN = "train.csv"
    VAL = "val.csv"
    TEST = "test.csv"
    tr_img, tr_tab, tr_y = load(TRAIN)
    va_img, va_tab, va_y = load(VAL)
    te_img, te_tab, te_y = load(TEST)

    mean = tr_tab.mean(axis=0)
    std = tr_tab.std(axis=0)
    tr_tab = (tr_tab - mean) / std
    va_tab = (va_tab - mean) / std
    te_tab = (te_tab - mean) / std

    tr_img = torch.tensor(tr_img, dtype=torch.float32)
    tr_tab = torch.tensor(tr_tab, dtype=torch.float32)
    tr_y = torch.tensor(tr_y)
    va_img = torch.tensor(va_img, dtype=torch.float32)
    va_tab = torch.tensor(va_tab, dtype=torch.float32)
    va_y = torch.tensor(va_y)
    te_img = torch.tensor(te_img, dtype=torch.float32)
    te_tab = torch.tensor(te_tab, dtype=torch.float32)
    te_y = torch.tensor(te_y)

    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.CrossEntropyLoss()

    n = tr_img.shape[0]
    batch_size = 40
    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    stale = 0

    for epoch in range(1, 41):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            out = model(tr_img[idx], tr_tab[idx])
            loss = loss_fn(out, tr_y[idx])
            loss.backward()
            opt.step()
            total += loss.item()
            batches += 1

        val_acc = accuracy(model, va_img, va_tab, va_y)
        print(f"epoch={epoch} loss={total / batches:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(model, te_img, te_tab, te_y)
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break

    print(f"best_epoch={best_epoch}")
    print(f"test_acc={best_test:.4f}")


main()
