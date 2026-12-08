import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class Bag(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(40, 16)
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        e = self.emb(x)
        m = e.mean(dim=1)
        return self.fc(m)


def load(name):
    d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32)  # cols=17
    x = torch.tensor(d[:, :16]).long()
    y = torch.tensor(d[:, 16]).long()
    return x, y


def main():
    try:
        x_tr, y_tr = load("train.csv")
    except OSError:
        print("error: cannot read train.csv")
        sys.exit(1)
    try:
        x_te, y_te = load("test.csv")
    except OSError:
        print("error: cannot read test.csv")
        sys.exit(1)

    torch.manual_seed(0)
    model = Bag()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=50, shuffle=True)

    for epoch in range(20):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(x_te)
        acc = (logits.argmax(1) == y_te).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
