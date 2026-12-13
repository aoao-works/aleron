import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.randn(256, 20)
y = (x[:, 0] > 0).long()
xt = torch.randn(64, 20)
yt = (xt[:, 0] > 0).long()


class Net(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc1 = nn.Linear(20, hidden)
        self.drop = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden, 2)

    def forward(self, x):
        h = self.drop(F.relu(self.fc1(x)))
        return self.fc2(h)


model = Net(32)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
total = 0.0
for epoch in range(20):
    model.train()
    for i in range(0, 256, 32):
        xb, yb = x[i:i + 32], y[i:i + 32]
        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item()
model.eval()
with torch.no_grad():
    probs = F.softmax(model(xt), dim=1)
    acc = (probs.argmax(1) == yt).float().mean().item()
num_batches = 20 * len(range(0, 256, 32))
print(f"loss={total / num_batches:.4f} acc={acc:.3f}")
