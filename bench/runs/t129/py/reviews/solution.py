from collections import Counter

import torch
import torch.nn as nn

PAD = 0
UNK = 1
MAXLEN = 16


def read_tsv(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            label, text = line.split("\t", 1)
            items.append((int(label), text))
    return items


def words(text):
    t = text.strip().lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split()


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


train = read_tsv("train.tsv")
test = read_tsv("test.tsv")

counts = Counter(w for _, text in train for w in words(text))
vocab = {}
for w in sorted(w for w, c in counts.items() if c >= 2):
    vocab[w] = len(vocab) + 2
V = len(vocab) + 2


def encode(text):
    ids = [vocab.get(w, UNK) for w in words(text)][:MAXLEN]
    ids += [PAD] * (MAXLEN - len(ids))
    return ids


Xtr = torch.tensor([encode(t) for _, t in train], dtype=torch.long)
ytr = torch.tensor([l for l, _ in train], dtype=torch.long)
Xte = torch.tensor([encode(t) for _, t in test], dtype=torch.long)
yte = torch.tensor([l for l, _ in test], dtype=torch.long)

torch.manual_seed(0)
model = Net(V)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    idx = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 32):
        b = idx[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[b]), ytr[b])
        loss.backward()
        opt.step()

with torch.no_grad():
    trained_logits = model(Xte)

torch.save(model.state_dict(), "model.pt")

loaded = Net(V)
loaded.load_state_dict(torch.load("model.pt"))
loaded.eval()

with torch.no_grad():
    loaded_logits = loaded(Xte)
    diff = (trained_logits - loaded_logits).abs().max().item()
    pred = loaded_logits.argmax(dim=1)
    acc = (pred == yte).float().mean().item()

print(f"reload_diff={diff}")
print(f"test_acc={acc}")
