import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(30, 32)
        self.q = nn.Linear(32, 32)
        self.k = nn.Linear(32, 32)
        self.v = nn.Linear(32, 32)
        self.o = nn.Linear(32, 32)
        self.ln = nn.LayerNorm(32)
        self.head = nn.Linear(32, 3)
        self.heads = 4
        self.dh = 8
        self.last_attn = None

    def forward(self, ids):
        h = self.emb(ids)
        B, T, D = h.shape

        def split(z):
            return z.view(B, T, self.heads, self.dh).transpose(1, 2)

        q = split(self.q(h))
        k = split(self.k(h))
        v = split(self.v(h))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        w = F.softmax(scores, dim=-1)
        self.last_attn = w
        c = (w @ v).transpose(1, 2).reshape(B, T, D)
        out = self.ln(self.o(c) + h)
        return self.head(out.mean(dim=1))


def make_net(seed):
    torch.manual_seed(seed)
    return AttnNet()


def main():
    torch.manual_seed(0)
    X = torch.randint(0, 30, (256, 10))

    teacher = make_net(1)
    teacher.eval()
    with torch.no_grad():
        y = teacher(X).argmax(dim=-1)

    student = make_net(2)
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(300):
        opt.zero_grad()
        loss = loss_fn(student(X), y)
        loss.backward()
        opt.step()

    student.eval()
    with torch.no_grad():
        logits = student(X)
    shape = list(student.last_attn.shape)
    print("attn_shape=[" + ", ".join(str(s) for s in shape) + "]")
    acc = (logits.argmax(dim=-1) == y).float().mean().item()
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
