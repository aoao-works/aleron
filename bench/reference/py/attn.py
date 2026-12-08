import math
import torch, torch.nn as nn, torch.nn.functional as F

class AttnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(30, 32)
        self.q, self.k, self.v, self.o = (nn.Linear(32, 32) for _ in range(4))
        self.ln = nn.LayerNorm(32)
        self.fc = nn.Linear(32, 3)

    def heads(self, t):
        B, T, _ = t.shape
        return t.view(B, T, 4, 8).transpose(1, 2)

    def attention(self, h):
        return F.softmax(self.heads(self.q(h)) @ self.heads(self.k(h)).transpose(-2, -1) / math.sqrt(8), dim=-1)

    def forward(self, x):
        h = self.emb(x)
        B, T, _ = h.shape
        ctx = (self.attention(h) @ self.heads(self.v(h))).transpose(1, 2).reshape(B, T, 32)
        return self.fc(self.ln(h + self.o(ctx)).mean(1))

torch.manual_seed(0)
X = torch.randint(0, 30, (256, 10))
torch.manual_seed(1); teacher = AttnNet()
torch.manual_seed(2); student = AttnNet()
with torch.no_grad(): y = teacher(X).argmax(1)
opt = torch.optim.Adam(student.parameters(), lr=0.01)
for _ in range(300):
    opt.zero_grad(); loss = F.cross_entropy(student(X), y); loss.backward(); opt.step()
with torch.no_grad():
    print(f"attn_shape={list(student.attention(student.emb(X)).shape)}")
    print(f"acc={(student(X).argmax(1) == y).float().mean().item()}")
