import torch, torch.nn as nn, torch.nn.functional as F
class TextNet(nn.Module):
    def __init__(self):
        super().__init__(); self.emb = nn.Embedding(50, 16); self.ln = nn.LayerNorm(16); self.fc = nn.Linear(16, 3)
    def forward(self, x):
        return self.fc(self.ln(self.emb(x)).mean(1))
torch.manual_seed(1); teacher = TextNet()
torch.manual_seed(2); student = TextNet()
X = torch.randint(0, 50, (256, 12))
with torch.no_grad(): y = teacher(X).argmax(1)
opt = torch.optim.Adam(student.parameters(), lr=0.02)
for _ in range(300):
    opt.zero_grad(); loss = F.cross_entropy(student(X), y); loss.backward(); opt.step()
print(f"acc={(student(X).argmax(1) == y).float().mean().item()}")
