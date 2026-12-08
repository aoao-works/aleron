import torch
import torch.nn as nn

torch.manual_seed(0)

N, D = 256, 8
X = torch.randn(N, D)
w_true = torch.randn(D, 1)
noise = torch.randn(N, 1) * 0.1
y = X @ w_true + noise

model = nn.Linear(D, 1)  # 8 -> 1 with bias
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

for _ in range(300):
    optimizer.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    final_mse = loss_fn(model(X), y).item()

print(f"mse={final_mse:.6f}")
