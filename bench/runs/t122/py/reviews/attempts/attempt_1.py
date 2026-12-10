import random
from collections import Counter

import torch
import torch.nn as nn

PAD = 0
UNK = 1
LEN = 16


def read_tsv(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            label, _, text = line.partition("\t")
            labels.append(int(label))
            texts.append(text)
    return labels, texts


def tokenize(text):
    t = text.lower()
    if t.endswith("!"):
        t = t[:-1]
    return [w for w in t.split(" ") if w]


train_labels, train_texts = read_tsv("train.tsv")
test_labels, test_texts = read_tsv("test.tsv")

train_tokens = [tokenize(t) for t in train_texts]
test_tokens = [tokenize(t) for t in test_texts]

counts = Counter(w for toks in train_tokens for w in toks)
vocab = {}
for w, c in counts.items():
    if c >= 2:
        vocab[w] = len(vocab) + 2
vocab_size = len(vocab) + 2


def encode(tokens_list):
    out = []
    for toks in tokens_list:
        ids = [vocab.get(w, UNK) for w in toks[:LEN]]
        ids += [PAD] * (LEN - len(ids))
        out.append(ids)
    return torch.tensor(out, dtype=torch.long)


Xtr = encode(train_tokens)
Xte = encode(test_tokens)
ytr = torch.tensor(train_labels, dtype=torch.long)
yte = torch.tensor(test_labels, dtype=torch.long)


class BagNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32, padding_idx=PAD)
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        return self.head(self.emb(x).mean(dim=1))


torch.manual_seed(0)
random.seed(0)
model = BagNet()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = Xtr.shape[0]
for epoch in range(20):
    perm = torch.randperm(n)
    for start in range(0, n, 32):
        idx = perm[start:start + 32]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

model.eval()
with torch.no_grad():
    trained_logits = model(Xte)

torch.save(model.state_dict(), "model.pt")

loaded = BagNet()
loaded.load_state_dict(torch.load("model.pt"))
loaded.eval()
with torch.no_grad():
    loaded_logits = loaded(Xte)
    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    pred = loaded_logits.argmax(dim=1)
    test_acc = (pred == yte).float().mean().item()

print(f"reload_diff={reload_diff}")
print(f"test_acc={test_acc}")
