import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
N_CLASSES = 10


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(16 * 7 * 7, N_CLASSES)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        return self.fc(x)


def make_images(n, gen):
    return torch.randn(n, 1, 28, 28, generator=gen)


def make_teacher(gen):
    return torch.randn(28 * 28, N_CLASSES, generator=gen)


def label(x, teacher):
    return (x.flatten(1) @ teacher).argmax(dim=1)


def train(model, x, y, steps=200):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f}")


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def main():
    g = torch.Generator().manual_seed(1)
    teacher = make_teacher(g)
    x = make_images(64, g)
    y = label(x, teacher)
    model = Net()
    train(model, x, y)
    print(f"acc={accuracy(model, x, y)}")


if __name__ == "__main__":
    main()
