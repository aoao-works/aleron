import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

X = torch.randn(64, 1, 16, 16)
Wt = torch.randn(256, 4)
flat = X.reshape(64, 256)
y = torch.argmax(flat @ Wt, dim=1)

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=0),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(144, 4),
)

opt = torch.optim.Adam(model.parameters(), lr=0.01)

for step in range(200):
    logits = model(X)
    loss = F.cross_entropy(logits, y)
    opt.zero_grad()
    loss.backward()
    opt.step()

pred = model(X).argmax(dim=1)
acc = (pred == y).float().mean().item()
print(f"acc={acc}")
