import torch
import torch.nn as nn

torch.manual_seed(0)
X = torch.randn(512, 20)
g = torch.Generator().manual_seed(1)
W = torch.randn(20, 4, generator=g)
y = (X @ W).argmax(dim=1)

model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 4))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for _ in range(300):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    acc = (model(X).argmax(dim=1) == y).float().mean().item()
print(f"acc={acc:.6f}")
