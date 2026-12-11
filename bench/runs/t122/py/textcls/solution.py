import torch
import torch.nn as nn


class TextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16)
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        h = self.norm(self.emb(x))
        h = h.mean(dim=1)
        return self.head(h)


g = torch.Generator().manual_seed(0)
X = torch.randint(0, 50, (256, 12), generator=g)

torch.manual_seed(100)
teacher = TextNet()
teacher.eval()
with torch.no_grad():
    y = torch.argmax(teacher(X), dim=1)

torch.manual_seed(200)
student = TextNet()
opt = torch.optim.Adam(student.parameters(), lr=0.02)
loss_fn = nn.CrossEntropyLoss()

for step in range(300):
    opt.zero_grad()
    loss = loss_fn(student(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    pred = student(X).argmax(dim=1)
    acc = (pred == y).float().mean().item()
print(f"acc={acc}")
