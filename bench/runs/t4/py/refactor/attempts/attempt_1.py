import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
N_CLASSES = 6
IN_CH, IMG = 3, 30


class Head(nn.Module):
    def __init__(self, in_features, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(IN_CH, 16, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.head = Head(32 * 4 * 4, N_CLASSES)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def make_images(n, gen):
    return torch.randn(n, IN_CH, IMG, IMG, generator=gen)


def make_teacher(gen):
    return torch.randn(IN_CH * IMG * IMG, N_CLASSES, generator=gen)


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

    g_test = torch.Generator().manual_seed(2)
    x_test = make_images(64, g_test)
    y_test = label(x_test, teacher)

    model = Net()
    train(model, x, y)
    print(f"test_acc={accuracy(model, x_test, y_test)}")
    print(f"acc={accuracy(model, x, y)}")


if __name__ == "__main__":
    main()
