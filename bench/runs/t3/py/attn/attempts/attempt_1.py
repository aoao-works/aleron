import math
import torch
import torch.nn as nn
import torch.nn.functional as F

V, T, D, H, C, N = 30, 10, 32, 4, 3, 256
HD = D // H


class AttnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.v = nn.Linear(D, D)
        self.o = nn.Linear(D, D)
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, C)

    def forward(self, x, return_attn=False):
        h = self.emb(x)  # [B,T,D]
        B, L, _ = h.shape

        def split(t):
            return t.view(B, L, H, HD).transpose(1, 2)  # [B,H,T,HD]

        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        scores = q @ k.transpose(-2, -1) / math.sqrt(HD)  # [B,H,T,T]
        w = torch.softmax(scores, dim=-1)  # over key positions
        ctx = (w @ v).transpose(1, 2).reshape(B, L, D)
        y = self.ln(self.o(ctx) + h)
        out = self.head(y.mean(dim=1))
        return (out, w) if return_attn else out


def main():
    torch.manual_seed(0)
    X = torch.randint(0, V, (N, T))

    torch.manual_seed(1)
    teacher = AttnNet()
    with torch.no_grad():
        Y = teacher(X).argmax(dim=1)

    torch.manual_seed(2)
    student = AttnNet()
    opt = torch.optim.Adam(student.parameters(), lr=0.01)
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(student(X), Y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits, w = student(X, return_attn=True)
        acc = (logits.argmax(dim=1) == Y).float().mean().item()
    print(f"label_counts={torch.bincount(Y, minlength=C).tolist()}")
    print(f"final_loss={loss.item():.4f}")
    print(f"attn_shape={list(w.shape)}")
    print(f"acc={acc:.4f}")


if __name__ == "__main__":
    main()
