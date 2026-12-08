import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(256, 8); w = torch.randn(8, 1); y = (X @ w).squeeze(1) + 0.1 * torch.randn(256)
m = nn.Linear(8, 1)
opt = torch.optim.SGD(m.parameters(), lr=0.05)
for _ in range(300):
    opt.zero_grad(); loss = ((m(X) - y) ** 2).mean(); loss.backward(); opt.step()
print(f"mse={((m(X) - y) ** 2).mean().item()}")
