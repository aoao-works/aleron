import math

import torch
import torch.nn as nn


class AttnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(30, 32)
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.out = nn.Linear(32, 32)
        self.ln = nn.LayerNorm(32)
        self.cls = nn.Linear(32, 3)
        self.att = None

    def forward(self, x):
        h = self.emb(x)
        b, t, d = h.shape
        q = self.q(h).reshape(b, t, 4, 8).transpose(1, 2)
        k = self.k(h).reshape(b, t, 4, 8).transpose(1, 2)
        v = self.v(h).reshape(b, t, 4, 8).transpose(1, 2)
        w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(8), dim=-1)
        self.att = w
        ctx = (w @ v).transpose(1, 2).reshape(b, t, d)
        h = self.ln(h + self.out(ctx))
        return self.cls(h.mean(dim=1))


def main():
    torch.manual_seed(0)
    X = torch.randint(0, 30, (256, 10))

    torch.manual_seed(1)
    teacher = AttnNet()
    with torch.no_grad():
        y = teacher(X).argmax(dim=1)

    torch.manual_seed(2)
    student = AttnNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(300):
        opt.zero_grad()
        loss = loss_fn(student(X), y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits = student(X)
    shape = list(student.att.shape)
    print(f"attn_shape={shape}")
    acc = (logits.argmax(dim=1) == y).float().mean().item()
    print(f"acc={acc}")


if __name__ == "__main__":
    main()
