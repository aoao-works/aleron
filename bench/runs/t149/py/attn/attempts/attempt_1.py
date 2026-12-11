import math

import torch
import torch.nn as nn


class AttnNet(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(30, 32)
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.o = nn.Linear(32, 32)
        self.ln = nn.LayerNorm(32)
        self.cls = nn.Linear(32, 3)
        self.last_att = None

    def forward(self, ids):
        h = self.emb(ids)                      # [B, T, 32]
        b, t, d = h.shape
        q = self.q(h).reshape(b, t, 4, 8).transpose(1, 2)   # [B, 4, T, 8]
        k = self.k(h).reshape(b, t, 4, 8).transpose(1, 2)
        v = self.v(h).reshape(b, t, 4, 8).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(8), dim=-1)  # [B, 4, T, T]
        self.last_att = att.detach()
        ctx = (att @ v).transpose(1, 2).reshape(b, t, d)
        out = self.ln(h + self.o(ctx))
        return self.cls(out.mean(1))


def main():
    gen = torch.Generator().manual_seed(0)
    X = torch.randint(0, 30, (256, 10), generator=gen)

    teacher = AttnNet(seed=1)
    student = AttnNet(seed=2)

    with torch.no_grad():
        labels = teacher(X).argmax(1)

    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(300):
        opt.zero_grad()
        loss = loss_fn(student(X), labels)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits = student(X)
    shape = list(student.last_att.shape)
    print(f"attn_shape=[{', '.join(str(d) for d in shape)}]")
    acc = (logits.argmax(1) == labels).float().mean().item()
    print(f"acc={acc}")


if __name__ == "__main__":
    main()
