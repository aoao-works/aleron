"""Speed benchmark: CNN, 4096 training / 4096 validation images, 4 epochs, validation every epoch.
SPEED_NO_GRAD=0 evaluates without torch.no_grad() (a common omission)."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

NO_GRAD = os.environ.get("SPEED_NO_GRAD", "1") == "1"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(32 * 8 * 8, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return self.fc(torch.flatten(x, 1))


def epoch(m, opt, x, y, seed):
    bs = 64
    p = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    xs, ys = x[p], y[p]
    total = 0.0
    for i in range(len(x) // bs):
        opt.zero_grad()
        loss = F.cross_entropy(m(xs[i * bs:(i + 1) * bs]), ys[i * bs:(i + 1) * bs])
        loss.backward()
        opt.step()
        total += loss.item()
    return total / (len(x) // bs)


def main():
    gen = lambda s: torch.Generator().manual_seed(s)  # noqa: E731
    teacher = torch.randn(3072, 10, generator=gen(2))
    x = torch.randn(4096, 3, 32, 32, generator=gen(1))
    y = (x.flatten(1) @ teacher).argmax(1)
    xv = torch.randn(4096, 3, 32, 32, generator=gen(3))
    yv = (xv.flatten(1) @ teacher).argmax(1)
    torch.manual_seed(0)
    m = Net()
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    for e in range(4):
        total = epoch(m, opt, x, y, e)
        if NO_GRAD:
            with torch.no_grad():
                acc = (m(xv).argmax(1) == yv).float().mean().item()
        else:
            acc = (m(xv).argmax(1) == yv).float().mean().item()
        print(f"epoch={e} loss={total} val_acc={acc}")


if __name__ == "__main__":
    main()
