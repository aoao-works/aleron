import torch
import torch.nn as nn

gx = torch.Generator().manual_seed(0)
X = torch.randn(256, 8, generator=gx)
gw = torch.Generator().manual_seed(1)
w_true = torch.randn(8, 1, generator=gw)
gn = torch.Generator().manual_seed(2)
noise = torch.randn(256, 1, generator=gn) * 0.1
y = X @ w_true + noise

torch.manual_seed(3)
model = nn.Linear(8, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.05)
loss_fn = nn.MSELoss()

for step in range(300):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    mse = loss_fn(model(X), y).item()
print(f"mse={mse}")
