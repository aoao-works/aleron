import torch
import torch.nn as nn
import torch.nn.functional as F

LEN, PAD, UNK = 16, 0, 1


def read(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            label, text = line.rstrip("\n").split("\t")
            rows.append((int(label), text.lower().rstrip("!").split(" ")))
    return rows


def encode(rows, vocab):
    ids = [[vocab.get(w, UNK) for w in ws[:LEN]] + [PAD] * (LEN - len(ws[:LEN])) for _, ws in rows]
    return torch.tensor(ids), torch.tensor([y for y, _ in rows])


class Bag(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.emb = nn.Embedding(v, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(1))


train, test = read("train.tsv"), read("test.tsv")
counts = {}
for _, ws in train:
    for w in ws:
        counts[w] = counts.get(w, 0) + 1
vocab = {w: i + 2 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= 2))}
x, y = encode(train, vocab)
xt, yt = encode(test, vocab)
torch.manual_seed(0)
m = Bag(len(vocab) + 2)
opt = torch.optim.Adam(m.parameters(), lr=0.01)
g = torch.Generator().manual_seed(0)
for e in range(20):
    p = torch.randperm(len(x), generator=g)
    for i in range(0, len(x) - 31, 32):
        b = p[i:i + 32]
        opt.zero_grad()
        F.cross_entropy(m(x[b]), y[b]).backward()
        opt.step()
torch.save(m.state_dict(), "model.pt")
back = Bag(len(vocab) + 2)
back.load_state_dict(torch.load("model.pt"))
with torch.no_grad():
    diff = (m(xt) - back(xt)).abs().max().item()
    acc = (back(xt).argmax(1) == yt).float().mean().item()
print(f"reload_diff={diff}")
print(f"test_acc={acc}")
