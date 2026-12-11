import torch
import torch.nn as nn

gx = torch.Generator().manual_seed(0)
X = torch.randn(64, 1, 16, 16, generator=gx)
gt = torch.Generator().manual_seed(1)
Wt = torch.randn(256, 4, generator=gt)
y = (X.reshape(64, 256) @ Wt).argmax(dim=1)

torch.manual_seed(2)
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, kernel_size=3, padding=0),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 3 * 3, 4),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for step in range(200):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    pred = model(X).argmax(dim=1)
    acc = (pred == y).float().mean().item()
print(f"acc={acc}")
