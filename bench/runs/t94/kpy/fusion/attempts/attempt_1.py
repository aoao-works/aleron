import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE = 12
N_PIX = SIDE * SIDE
N_TAB = 6
N_CLASSES = 5
BATCH = 40
MAX_EPOCHS = 40
PATIENCE = 4
LR = 0.005

torch.manual_seed(0)


def load_csv(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    images = torch.tensor(data[:, :N_PIX]).reshape(-1, 1, SIDE, SIDE)
    tabular = torch.tensor(data[:, N_PIX:N_PIX + N_TAB])
    y = torch.tensor(data[:, N_PIX + N_TAB].astype(np.int64))
    return images, tabular, y


class ImageBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Linear(32 * (SIDE // 2) * (SIDE // 2), 48)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return F.relu(self.out(x))


class TabularBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_TAB, 32)
        self.fc2 = nn.Linear(32, 16)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.relu(self.fc2(x))


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = ImageBranch()
        self.tabular = TabularBranch()
        self.img_proj = nn.Linear(48, 64)
        self.head = nn.Linear(64 + 16, N_CLASSES)

    def forward(self, img, tab):
        img_feat = self.image(img)
        tab_feat = self.tabular(tab)
        fused = torch.cat([F.relu(self.img_proj(img_feat)), tab_feat], dim=1)
        return self.head(fused)


def accuracy(model, img, tab, y):
    model.eval()
    with torch.no_grad():
        logits = model(img, tab)
        pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    train_img, train_tab, train_y = load_csv("train.csv")
    val_img, val_tab, val_y = load_csv("val.csv")
    test_img, test_tab, test_y = load_csv("test.csv")

    mean = train_tab.mean(dim=0)
    std = train_tab.std(dim=0)
    train_tab = (train_tab - mean) / std
    val_tab = (val_tab - mean) / std
    test_tab = (test_tab - mean) / std

    model = FusionNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    n_train = train_img.shape[0]
    best_val = -1.0
    best_epoch = 0
    best_test = 0.0
    bad_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train)
        loss_sum = 0.0
        n_batches = 0
        for start in range(0, n_train, BATCH):
            idx = perm[start:start + BATCH]
            optimizer.zero_grad()
            logits = model(train_img[idx], train_tab[idx])
            loss = criterion(logits, train_y[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1
        mean_loss = loss_sum / n_batches
        val_acc = accuracy(model, val_img, val_tab, val_y)
        print("epoch=" + str(epoch) + " loss=" + str(mean_loss) + " val_acc=" + str(val_acc))

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_test = accuracy(model, test_img, test_tab, test_y)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    print("best_epoch=" + str(best_epoch))
    print("test_acc=" + str(best_test))


if __name__ == "__main__":
    main()
