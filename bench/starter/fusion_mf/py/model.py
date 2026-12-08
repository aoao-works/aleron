"""The fusion network: an image branch and a tabular branch, projected and summed."""
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 4


class ImageBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Linear(16 * 2 * 2, 32)

    def forward(self, x):
        x = self.pool(F.relu(self.c1(x)))
        x = self.pool(F.relu(self.c2(x)))
        return F.relu(self.out(x.flatten(1)))


class TabBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 16)

    def forward(self, f):
        return F.relu(self.fc(f))


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = ImageBranch()
        self.tab = TabBranch()
        self.img_proj = nn.Linear(32, 64)
        self.tab_proj = nn.Linear(16, 64)
        self.head = nn.Linear(64, N_CLASSES)

    def forward(self, img, feat):
        h = F.relu(self.img_proj(self.image(img)) + self.tab_proj(self.tab(feat)))
        return self.head(h)
