import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(64, 1, 16, 16); Wt = torch.randn(256, 4); y = (X.flatten(1) @ Wt).argmax(1)
m = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                  nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(16 * 4 * 4, 4))
opt = torch.optim.Adam(m.parameters(), lr=0.01)
for _ in range(200):
    opt.zero_grad(); loss = F.cross_entropy(m(X), y); loss.backward(); opt.step()
print(f"acc={(m(X).argmax(1) == y).float().mean().item()}")
