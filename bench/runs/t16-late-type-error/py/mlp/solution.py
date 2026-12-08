import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(512, 20)
W = torch.randn(20, 4)
y = (X @ W).argmax(1)
m = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 4))
opt = torch.optim.Adam(m.parameters(), lr=0.01)
for _ in range(300):
    opt.zero_grad(); loss = F.cross_entropy(m(X), y); loss.backward(); opt.step()
print("acc=" + str((m(X).argmax(1) == y).float().mean().item()))
