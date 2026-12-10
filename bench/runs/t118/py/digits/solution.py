import numpy as np
import torch
from torch import nn


def load(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    X = arr[:, :-1].astype(np.float32).reshape(-1, 1, 8, 8)
    y = arr[:, -1].astype(np.int64)
    return torch.from_numpy(X), torch.from_numpy(y)


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    model.train()
    return (pred == y).float().mean().item()


X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 2 * 2, 4),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
gen = torch.Generator().manual_seed(0)

for epoch in range(15):
    order = torch.randperm(len(X_train), generator=gen)
    for i in range(0, len(X_train), 64):
        idx = order[i:i + 64]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

print(f"test_acc={accuracy(model, X_test, y_test)}")
