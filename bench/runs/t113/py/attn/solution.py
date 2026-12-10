import math

import torch
import torch.nn as nn


class AttnNet(nn.Module):
    def __init__(self, vocab=30, d=32, heads=4):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.emb = nn.Embedding(vocab, d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 3)

    def forward(self, x):
        h = self.emb(x)  # [B, T, 32]
        B, T, D = h.shape

        def split(t):
            return t.view(B, T, self.h, self.dh).transpose(1, 2)  # [B, 4, T, 8]

        q = split(self.q(h))
        k = split(self.k(h))
        v = split(self.v(h))
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dh), dim=-1)  # [B, 4, T, T]
        ctx = (att @ v).transpose(1, 2).reshape(B, T, D)
        out = self.ln(h + self.o(ctx))
        logits = self.head(out.mean(dim=1))
        return logits, att


def main():
    torch.manual_seed(0)
    X = torch.randint(0, 30, (256, 10))

    torch.manual_seed(1)
    teacher = AttnNet()
    teacher.eval()
    with torch.no_grad():
        labels = teacher(X)[0].argmax(dim=-1)

    torch.manual_seed(2)
    student = AttnNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(300):
        opt.zero_grad()
        logits, _ = student(X)
        loss = loss_fn(logits, labels)
        loss.backward()
        opt.step()

    student.eval()
    with torch.no_grad():
        logits, att = student(X)
        print(f"attn_shape={list(att.shape)}")
        acc = (logits.argmax(dim=-1) == labels).float().mean().item()
    print(f"acc={acc}")


if __name__ == "__main__":
    main()
