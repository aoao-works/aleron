import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
Z = torch.randn(512, 4); A = torch.randn(4, 32); X = torch.tanh(Z @ A)
C = torch.randn(4, 3); y = (Z @ C).argmax(1)
enc = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
dec = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.01)
for _ in range(500):
    opt.zero_grad(); loss = F.mse_loss(dec(enc(X)), X); loss.backward(); opt.step()
with torch.no_grad(): print(f"recon={F.mse_loss(dec(enc(X)), X).item()}")
for p in enc.parameters(): p.requires_grad_(False)
head = nn.Linear(4, 3)
opt = torch.optim.Adam(head.parameters(), lr=0.05)
for _ in range(300):
    opt.zero_grad(); loss = F.cross_entropy(head(enc(X)), y); loss.backward(); opt.step()
with torch.no_grad(): print(f"acc={(head(enc(X)).argmax(1) == y).float().mean().item()}")
