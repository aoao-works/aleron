import torch
import torch.nn as nn

gx = torch.Generator().manual_seed(0)
X = torch.randn(512, 20, generator=gx)
gw = torch.Generator().manual_seed(1)
W = torch.randn(20, 4, generator=gw)
y = (X @ W).argmax(dim=1)

torch.manual_seed(2)
model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 4))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for step in range(300):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    pred = model(X).argmax(dim=1)
    acc = (pred == y).float().mean().item()
print(f"acc={acc}")
