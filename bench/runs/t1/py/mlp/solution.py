import torch
import torch.nn as nn

g1 = torch.Generator().manual_seed(0)
g2 = torch.Generator().manual_seed(1)
torch.manual_seed(2)

X = torch.randn(512, 20, generator=g1, dtype=torch.float32)
W = torch.randn(20, 4, generator=g2, dtype=torch.float32)
y = torch.argmax(X @ W, dim=1)

model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 4))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for step in range(300):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    acc = (model(X).argmax(dim=1) == y).float().mean().item()

print(f"final loss={loss.item():.4f}")
print(f"acc={acc:.4f}")
