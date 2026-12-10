import math

import torch
import torch.nn as nn


class AttnNet(nn.Module):
    def __init__(self, vocab=30, d=32, heads=4, classes=3):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.emb = nn.Embedding(vocab, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, classes)

    def forward(self, x):
        h = self.emb(x)                       # [B, T, 32]
        b, t, d = h.shape

        def split(z):
            return z.reshape(b, t, self.heads, self.dh).transpose(1, 2)   # [B, 4, T, 8]

        q = split(self.q(h))
        k = split(self.k(h))
        v = split(self.v(h))
        w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dh), dim=-1)  # [B, 4, T, T]
        ctx = (w @ v).transpose(1, 2).reshape(b, t, d)                          # [B, T, 32]
        h = self.norm(h + self.o(ctx))
        return self.cls(h.mean(dim=1)), w


def main():
    torch.manual_seed(0)
    X = torch.randint(0, 30, (256, 10))

    torch.manual_seed(1)
    teacher = AttnNet()
    with torch.no_grad():
        y = teacher(X)[0].argmax(dim=1)

    torch.manual_seed(2)
    student = AttnNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(300):
        opt.zero_grad()
        logits, _ = student(X)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits, w = student(X)
        acc = (logits.argmax(dim=1) == y).float().mean().item()
    print(f"attn_shape={list(w.shape)}")
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
