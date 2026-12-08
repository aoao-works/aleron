import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def find_file(name):
    for folder in [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name)


def load(name):
    data = np.loadtxt(find_file(name), delimiter=",", skiprows=1, dtype=np.float32)
    pixels = data[:, :64].reshape(-1, 1, 8, 8)
    labels = data[:, 64].astype(np.int64)
    return torch.from_numpy(np.ascontiguousarray(pixels)), torch.from_numpy(labels)


def main():
    torch.manual_seed(0)

    x_train, y_train = load("train.csv")
    x_test, y_test = load("test.csv")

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

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)

    for _ in range(15):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = model(x_test).argmax(dim=1)
        accuracy = (predictions == y_test).float().mean().item()

    print(f"test_acc={accuracy:.4f}")


if __name__ == "__main__":
    main()
