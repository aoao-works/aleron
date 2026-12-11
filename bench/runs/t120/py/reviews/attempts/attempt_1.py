import collections

import torch
import torch.nn as nn

PAD = 0
UNK = 1
MAXLEN = 16


def read_tsv(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line:
                continue
            label, text = line.split("\t", 1)
            labels.append(int(label))
            texts.append(text)
    return labels, texts


def tokenize(text):
    text = text.lower()
    if text.endswith("!"):
        text = text[:-1]
    return text.split()


class Bag(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.head = nn.Linear(32, 2)

    def forward(self, ids):
        return self.head(self.emb(ids).mean(dim=1))


train_labels, train_texts = read_tsv("train.tsv")
test_labels, test_texts = read_tsv("test.tsv")

train_tokens = [tokenize(t) for t in train_texts]
test_tokens = [tokenize(t) for t in test_texts]

counts = collections.Counter(w for toks in train_tokens for w in toks)
word_to_id = {}
for w, c in counts.items():
    if c >= 2:
        word_to_id[w] = len(word_to_id) + 2
vocab_size = len(word_to_id) + 2  # padding and unknown


def encode(tokens_list):
    rows = []
    for toks in tokens_list:
        ids = [word_to_id.get(w, UNK) for w in toks[:MAXLEN]]
        ids += [PAD] * (MAXLEN - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


Xtr = encode(train_tokens)
Xte = encode(test_tokens)
ytr = torch.tensor(train_labels, dtype=torch.long)
yte = torch.tensor(test_labels, dtype=torch.long)

torch.manual_seed(0)
model = Bag(vocab_size)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
n = Xtr.shape[0]
batch = 32

for epoch in range(20):
    perm = torch.randperm(n)
    for start in range(0, n, batch):
        idx = perm[start:start + batch]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()

torch.save(model.state_dict(), "model.pt")

with torch.no_grad():
    logits_trained = model(Xte)

loaded = Bag(vocab_size)
loaded.load_state_dict(torch.load("model.pt"))
loaded.eval()

with torch.no_grad():
    logits_loaded = loaded(Xte)

reload_diff = (logits_trained - logits_loaded).abs().max().item()
print(f"reload_diff={reload_diff}")

test_acc = (logits_loaded.argmax(dim=1) == yte).float().mean().item()
print(f"test_acc={test_acc}")
